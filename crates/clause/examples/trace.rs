//! Follows one message through adapter training: scores, probabilities and rank after every epoch. Same settings as `clause eval`.
#[path = "../src/adapter.rs"]
#[allow(dead_code)]
mod adapter;
use adapter::Adapter;
use rayon::prelude::*;
use ragcore::{simd::dot_f32, stats::mean};
use serde_json::{json, Value};
use std::path::Path;
const R: &str = "results";
fn main() -> anyhow::Result<()> {
    let cs: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(format!("{R}/clauses.json"))?)?;
    let cl: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(format!("{R}/claims.json"))?)?;
    let enc = embed::Encoder::load(Path::new("models/bge-small-en-v1.5"), embed::device(false)?, 512, true)?;
    let d = enc.dim;
    let pre = "Represent this sentence for searching relevant passages: ";
    let s = |v: &Value, k: &str| v[k].as_str().unwrap().to_string();
    let u = |v: &Value, k: &str| v[k].as_u64().unwrap() as usize;
    let full: Vec<String> = cs.iter().map(|c| format!("{} > {}\n{}", s(c, "policy"), s(c, "path"), s(c, "text"))).collect();
    let docs = enc.embed(&full, 8192)?;
    let fam: Vec<usize> = cs.iter().map(|c| u(c, "family")).collect();
    let part = |p: &str| cl.iter().filter(|c| s(c, "split") == p).collect::<Vec<_>>();
    let (tr, dv, te) = (part("train"), part("dev"), part("test"));
    let emb = |v: &[&Value], k: &str| enc.embed(&v.iter().map(|x| format!("{pre}{}", s(x, k))).collect::<Vec<_>>(), 8192);
    let mut q = emb(&tr, "plain")?;
    q.extend(emb(&tr, "close")?);
    let pos: Vec<Vec<usize>> = tr.iter().chain(&tr).map(|c| (0..cs.len()).filter(|j| fam[*j] == u(c, "family")).collect()).collect();
    let (dq, tq) = (emb(&dv, "plain")?, emb(&te, "plain")?);
    let score = |v: &[f32]| -> Vec<f32> { (0..cs.len()).map(|j| dot_f32(v, &docs[j * d..(j + 1) * d])).collect() };
    let rank = |s: &[f32], f: usize| { let b = (0..s.len()).filter(|j| fam[*j] == f).map(|j| s[j]).fold(f32::MIN, f32::max); 1 + s.iter().filter(|x| **x > b).count() };
    let prob = |s: &[f32]| -> Vec<f64> { let m = s.iter().copied().fold(f32::MIN, f32::max); let e: Vec<f64> = s.iter().map(|x| ((x - m) as f64 / 0.03).exp()).collect(); let z: f64 = e.iter().sum(); e.iter().map(|x| x / z).collect() };
    let mut log: Vec<Vec<usize>> = vec![];
    let mut norms = vec![];
    let mut loss = vec![];
    let mut devs = vec![];
    let (ad, _, best) = Adapter::train(&q, d, &docs, &pos, 40, 3e-4, 1e-3, 1, |a| {
        log.push((0..te.len()).into_par_iter().map(|i| rank(&score(&a.apply(&tq[i * d..(i + 1) * d])), u(te[i], "family"))).collect());
        norms.push(dot_f32(&a.w, &a.w).sqrt());
        loss.push(mean(&(0..pos.len()).into_par_iter().map(|i| { let p = prob(&score(&a.apply(&q[i * d..(i + 1) * d]))); -mean(&pos[i].iter().map(|j| p[*j].max(1e-12).ln()).collect::<Vec<_>>()) }).collect::<Vec<_>>()));
        let v = mean(&(0..dv.len()).into_par_iter().map(|i| 1.0 / rank(&score(&a.apply(&dq[i * d..(i + 1) * d])), u(dv[i], "family")) as f64).collect::<Vec<_>>());
        devs.push(v);
        v
    });
    // messages the adapter rescued, with one right clause, shortest first
    let mut pick: Vec<usize> = (0..te.len()).filter(|i| (8..80).contains(&log[0][*i]) && log[best][*i] == 1).collect();
    pick.sort_by_key(|i| s(te[*i], "plain").len());
    let show = |a: Option<&Adapter>, i: usize| {
        let x = &tq[i * d..(i + 1) * d];
        let sc = score(&a.map_or(x.to_vec(), |a| a.apply(x)));
        let p = prob(&sc);
        let mut o: Vec<usize> = (0..sc.len()).collect();
        o.sort_by(|a, b| sc[*b].total_cmp(&sc[*a]));
        let right = o.iter().position(|j| fam[*j] == u(te[i], "family")).unwrap();
        let mut k: Vec<usize> = (0..6).collect();
        if right > 5 { k.push(right); }
        k.iter().map(|r| json!({"rank":r+1,"score":sc[o[*r]],"p":p[o[*r]],"right":fam[o[*r]]==u(te[i],"family"),"path":s(&cs[o[*r]],"path"),"text":s(&cs[o[*r]],"text").chars().take(160).collect::<String>()})).collect::<Vec<_>>()
    };
    let cand: Vec<Value> = pick.iter().take(12).map(|i| json!({"i":i,"plain":s(te[*i],"plain"),"ranks":log.iter().map(|l| l[*i]).collect::<Vec<_>>(),"clause":s(&cs[u(te[*i],"clause")],"text").chars().take(300).collect::<String>(),"before":show(None,*i),"after":show(Some(&ad),*i)})).collect();
    // all scores of one message, before and after: 80 bins of width 0.0125 from 0 to 1 (negative scores go to bin 0)
    let dist = |a: Option<&Adapter>, i: usize| { let x = &tq[i * d..(i + 1) * d]; let sc = score(&a.map_or(x.to_vec(), |a| a.apply(x))); let mut h = vec![0usize; 80]; sc.iter().for_each(|v| h[((v / 0.0125).max(0.0) as usize).min(79)] += 1); let m = sc.iter().sum::<f32>() / sc.len() as f32; let sd = (sc.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / sc.len() as f32).sqrt(); json!({"mean":m,"sd":sd,"max":sc.iter().copied().fold(f32::MIN, f32::max),"min":sc.iter().copied().fold(f32::MAX, f32::min),"hist":h}) };
    let spread: Vec<Value> = pick.iter().take(12).map(|i| json!({"i":i,"before":dist(None,*i),"after":dist(Some(&ad),*i)})).collect();
    // padding: share of wasted positions with and without sorting by length
    let len: Vec<usize> = full.iter().map(|t| enc.count_tokens(t).min(510) + 2).collect();
    let waste = |v: &[usize]| { let (mut cells, mut i) = (0usize, 0); while i < v.len() { let b = &v[i..(i + 32).min(v.len())]; cells += b.iter().max().unwrap() * b.len(); i += b.len(); } (cells, 1.0 - v.iter().sum::<usize>() as f64 / cells as f64) };
    let mut so = len.clone();
    so.sort();
    let five = |l: &Vec<usize>| l.iter().filter(|r| **r <= 5).count() as f64 / l.len() as f64;
    println!("{}", serde_json::to_string(&json!({"spread":spread,"best":best,"loss":loss,"dev":devs,"norm":norms,"r5":log.iter().map(five).collect::<Vec<_>>(),"worse":(0..te.len()).filter(|i| log[0][*i]<=5 && log[best][*i]>5).count(),"better":(0..te.len()).filter(|i| log[0][*i]>5 && log[best][*i]<=5).count(),"tests":te.len(),"cand":cand,"tokens":{"sum":len.iter().sum::<usize>(),"min":so[0],"median":so[so.len()/2],"max":so[so.len()-1],"unsorted":waste(&len),"sorted":waste(&so)}}))?);
    Ok(())
}
