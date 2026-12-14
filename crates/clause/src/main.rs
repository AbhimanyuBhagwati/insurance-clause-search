//! Project 2: find the policy clause a claim turns on, even when the claim shares no wording with it.
mod adapter;
mod corpus;
use adapter::Adapter;
use anyhow::Result;
use clap::{Parser, Subcommand};
use corpus::*;
use ragcore::{
    bm25::{rank, rrf, terms, Bm25},
    llm::{Llm, Opts},
    simd::*,
    stats::*,
};
use rand::{seq::SliceRandom, SeedableRng};
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::{path::Path, time::Instant};
#[derive(Parser)]
struct A {
    #[command(subcommand)]
    c: C,
    #[arg(long, global = true, default_value = "http://127.0.0.1:8100")]
    base: String,
}
#[derive(Subcommand)]
enum C {
    /// Parse the policies into clauses
    Clauses,
    /// Write paired claims (close wording, plain wording) for sampled clauses with the local model
    Claims {
        #[arg(long, default_value_t = 1200)]
        n: usize,
    },
    /// Compare every retriever on held-out clause families
    Eval {
        #[arg(long, default_value = "models/bge-small-en-v1.5")]
        model: String,
        #[arg(long)]
        rewrite: bool,
        /// Take the test claims from this result file instead, to test on another writer's wording
        #[arg(long)]
        test: Option<String>,
        /// Only measure how accuracy grows with the number of training claims
        #[arg(long)]
        curve: bool,
        /// Stop after measuring the time per claim
        #[arg(long)]
        time_only: bool,
    },
    /// Rewrite the test situations as rough text messages, with whatever model is being served
    Shift,
}
const R: &str = "results";
#[derive(Serialize, Deserialize, Clone)]
struct Claim {
    clause: usize,
    family: usize,
    split: String,
    close: String,
    plain: String,
    overlap_close: f64,
    overlap_plain: f64,
}
fn content(t: &str) -> FxHashSet<String> {
    const STOP: &str = " the and for that this with from was were are our you your have has had not but his her its they them their will would can could any all who what when where which been being into after before then than just out about over under some there here also only because while during within upon such other may must shall if is in on at of to a an i my we it be as by or so do did me no up ";
    terms(t).filter(|x| x.len() > 2 && !STOP.contains(&format!(" {x} "))).collect()
}
/// Share of the claim's content words that also appear in the clause.
fn overlap(claim: &str, clause: &str) -> f64 {
    let (a, b) = (content(claim), content(clause));
    a.iter().filter(|x| b.contains(*x)).count() as f64 / a.len().max(1) as f64
}
fn clauses() -> Result<Vec<Clause>> {
    Ok(serde_json::from_str(&std::fs::read_to_string(format!("{R}/clauses.json"))?)?)
}
fn save<T: Serialize>(f: &str, x: &T) -> Result<()> {
    Ok(std::fs::write(format!("{R}/{f}"), serde_json::to_string_pretty(x)?)?)
}

fn main() -> Result<()> {
    let a = A::parse();
    let rt = tokio::runtime::Runtime::new()?;
    let llm = Llm::new(&a.base, "llm").with_cache(Path::new("data/cache/p2.jsonl"))?;
    match a.c {
        C::Clauses => {
            let c = corpus::load(
                &std::fs::read_to_string("data/insurance/cfr44-61.xml")?,
                &std::fs::read_to_string("data/insurance/cfr7-457.xml")?,
            );
            println!("{} clauses, {} families", c.len(), c.iter().map(|x| x.family).collect::<FxHashSet<_>>().len());
            save("clauses.json", &c)?;
        }
        C::Claims { n } => {
            let cs = clauses()?;
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(21);
            let mut pick: Vec<&Clause> = cs
                .iter()
                .filter(|c| {
                    (25..=230).contains(&c.words())
                        && !c.path.to_lowercase().contains("definition")
                        && !c.path.contains("Example")
                        && !c.path.to_lowercase().contains("contract change")
                })
                .collect();
            pick.shuffle(&mut r);
            let mut seen = FxHashSet::default();
            pick.retain(|c| seen.insert(c.family));
            pick.truncate(n); // one clause per family: no near-duplicate crosses a split
            let schema = serde_json::json!({"type":"object","properties":{"close":{"type":"string","maxLength":420},"plain":{"type":"string","maxLength":420}},"required":["close","plain"],"additionalProperties":false});
            let sys = "You write short insurance claim messages from policyholders. Given one policy clause, invent a specific, realistic situation that this clause decides. Describe the same situation twice. \"close\": uses the clause's own technical terms. \"plain\": how an ordinary person would say it out loud, with everyday words, concrete details, and none of the clause's technical terms. Both are 1 to 3 sentences, first person, and mention what is insured (the kind of building or the crop). Never mention the clause, section numbers, or whether it is covered.";
            let p: Vec<(String, String)> = pick
                .iter()
                .map(|c| (sys.into(), format!("Policy: {}\nSection: {}\nClause: {}", c.policy, c.path, c.text)))
                .collect();
            let t = Instant::now();
            let out = rt.block_on(llm.many(
                &p,
                16,
                &Opts { max_tokens: 260, temperature: 0.0, schema: Some(schema), ..Default::default() },
            ))?;
            println!("{} claims in {:.0}s", out.len(), t.elapsed().as_secs_f64());
            let mut v = vec![];
            for (i, (c, o)) in pick.iter().zip(out).enumerate() {
                #[derive(Deserialize)]
                struct P {
                    close: String,
                    plain: String,
                }
                let Ok(x) = serde_json::from_str::<P>(&o.text) else { continue };
                if x.plain.len() < 30 || x.close.len() < 30 {
                    continue;
                }
                let sp = if i * 100 / pick.len() < 55 {
                    "train"
                } else if i * 100 / pick.len() < 67 {
                    "dev"
                } else {
                    "test"
                };
                v.push(Claim {
                    clause: c.id,
                    family: c.family,
                    split: sp.into(),
                    overlap_close: overlap(&x.close, &c.text),
                    overlap_plain: overlap(&x.plain, &c.text),
                    close: x.close,
                    plain: x.plain,
                });
            }
            println!(
                "{} usable; word overlap with the clause: close {:.2}, plain {:.2}",
                v.len(),
                mean(&v.iter().map(|x| x.overlap_close).collect::<Vec<_>>()),
                mean(&v.iter().map(|x| x.overlap_plain).collect::<Vec<_>>())
            );
            for x in v.iter().filter(|x| x.split == "test").take(5) {
                println!(
                    "\nCLAUSE {}\nCLOSE  {}\nPLAIN  {}",
                    cs[x.clause].text.chars().take(260).collect::<String>(),
                    x.close,
                    x.plain
                );
            }
            save("claims.json", &v)?;
        }
        C::Shift => {
            let cs = clauses()?;
            let cl: Vec<Claim> = serde_json::from_str(&std::fs::read_to_string(format!("{R}/claims.json"))?)?;
            let te: Vec<Claim> = cl.into_iter().filter(|c| c.split == "test").collect();
            let sys = "You are a policyholder texting your insurance agent from your phone. Invent one concrete event that the given policy clause would decide, and write only the text message you would send about it. Write the way people text: short, informal, 1 or 2 sentences, lowercase is fine, a typo is fine. Use no insurance terms, do not mention the policy or the clause, and do not say whether it is covered. Make clear what kind of building or crop it is.";
            let p: Vec<(String, String)> = te
                .iter()
                .map(|c| (sys.into(), format!("Policy: {}\nClause: {}", cs[c.clause].policy, cs[c.clause].text)))
                .collect();
            // the cache key does not include the model, so this prompt must not be reused with another one
            let o = rt.block_on(llm.many(&p, 8, &Opts { max_tokens: 90, temperature: 0.7, ..Default::default() }))?;
            let v: Vec<Claim> = te
                .into_iter()
                .zip(o)
                .map(|(c, o)| {
                    let t = o.text.trim().trim_matches('"').to_string();
                    Claim { overlap_plain: overlap(&t, &cs[c.clause].text), plain: t, ..c }
                })
                .filter(|c| c.plain.len() >= 20)
                .collect();
            let ov = mean(&v.iter().map(|x| x.overlap_plain).collect::<Vec<_>>());
            println!("{} messages, word overlap with the clause {ov:.2}", v.len());
            for x in v.iter().take(12) {
                println!("  {}", x.plain);
            }
            save("claims_shift.json", &v)?;
        }
        C::Eval { model, rewrite, test, curve, time_only } => {
            let cs = clauses()?;
            let cl: Vec<Claim> = serde_json::from_str(&std::fs::read_to_string(format!("{R}/claims.json"))?)?;
            let name = Path::new(&model).file_name().unwrap().to_string_lossy().to_string();
            let enc = embed::Encoder::load(Path::new(&model), embed::device(false)?, 512, true)?;
            let d = enc.dim;
            let pre =
                if name.starts_with("bge") { "Represent this sentence for searching relevant passages: " } else { "" };
            let full: Vec<String> = cs.iter().map(|c| c.full()).collect();
            let docs = enc.embed(&full, 8192)?;
            let bm = Bm25::build(&full);
            let fam: Vec<Vec<usize>> =
                (0..cs.len()).map(|f| cs.iter().filter(|c| c.family == f).map(|c| c.id).collect()).collect();
            let emb = |v: &[String]| enc.embed(&v.iter().map(|x| format!("{pre}{x}")).collect::<Vec<_>>(), 8192);
            let part = |s: &str| cl.iter().filter(|c| c.split == s).cloned().collect::<Vec<_>>();
            let (tr, dv, mut te) = (part("train"), part("dev"), part("test"));
            if let Some(f) = &test {
                te = serde_json::from_str(&std::fs::read_to_string(format!("{R}/{f}"))?)?;
            }
            let texts = |v: &[Claim], plain: bool| {
                v.iter().map(|c| if plain { c.plain.clone() } else { c.close.clone() }).collect::<Vec<_>>()
            };
            let at = |v: &[f32], i: usize| v[i * d..(i + 1) * d].to_vec();
            let dense =
                |q: &[f32]| -> Vec<f32> { (0..cs.len()).map(|j| dot_f32(q, &docs[j * d..(j + 1) * d])).collect() };
            let rk = |o: &[usize], f: usize| o.iter().position(|x| cs[*x].family == f).unwrap() + 1;
            // ---- adapter, trained on other clause families; epoch chosen on dev
            let mut q = emb(&texts(&tr, true))?;
            q.extend(emb(&texts(&tr, false))?);
            let pos: Vec<Vec<usize>> = tr.iter().chain(&tr).map(|c| fam[c.family].clone()).collect();
            let dq = emb(&texts(&dv, true))?;
            if curve {
                let qe = emb(&texts(&te, true))?;
                let r5 = |f: &(dyn Fn(usize) -> Vec<f32> + Sync)| {
                    let hit = |i: usize| (rk(&rank(&dense(&f(i))), te[i].family) <= 5) as u8 as f64;
                    mean(&(0..te.len()).into_par_iter().map(hit).collect::<Vec<_>>())
                };
                let mut out = vec![serde_json::json!({"claims":0,"seed":0,"r5":r5(&|i| at(&qe, i))})];
                for n in [25, 50, 100, 200, 400, tr.len()] {
                    for seed in 1..=3u64 {
                        let mut ix: Vec<usize> = (0..tr.len()).collect();
                        ix.shuffle(&mut rand_chacha::ChaCha8Rng::seed_from_u64(seed));
                        ix.truncate(n);
                        let (mut sq, mut sp) = (vec![], vec![]);
                        for j in ix.iter().copied().chain(ix.iter().map(|i| i + tr.len())) {
                            sq.extend(at(&q, j));
                            sp.push(pos[j].clone());
                        }
                        let t = Instant::now();
                        let (ad, ..) = Adapter::train(&sq, d, &docs, &sp, 40, 3e-4, 1e-3, seed, |a| {
                            let rr = |i: usize| 1.0 / rk(&rank(&dense(&a.apply(&at(&dq, i)))), dv[i].family) as f64;
                            mean(&(0..dv.len()).into_par_iter().map(rr).collect::<Vec<_>>())
                        });
                        let (s, v) = (t.elapsed().as_secs_f64(), r5(&|i| ad.apply(&at(&qe, i))));
                        println!("{name}: {n:4} claims, seed {seed}: R@5 {v:.3} in {s:.1}s");
                        out.push(serde_json::json!({"claims":n,"seed":seed,"r5":v,"train_s":s}));
                    }
                }
                return save(&format!("curve_{name}.json"), &out);
            }
            let t = Instant::now();
            let (ad, dev, ep) = Adapter::train(&q, d, &docs, &pos, 40, 3e-4, 1e-3, 1, |a| {
                mean(
                    &(0..dv.len())
                        .into_par_iter()
                        .map(|i| 1.0 / rk(&rank(&dense(&a.apply(&dq[i * d..(i + 1) * d]))), dv[i].family) as f64)
                        .collect::<Vec<_>>(),
                )
            });
            let ts = t.elapsed().as_secs_f64();
            let t = Instant::now();
            for i in 0..20_000 {
                std::hint::black_box(ad.apply(&dq[i % dv.len() * d..(i % dv.len() + 1) * d]));
            }
            let apply_us = t.elapsed().as_secs_f64() * 1e6 / 20_000.0;
            println!("{name}: adapter trained in {ts:.1}s, {} KB, best epoch {ep}, dev MRR {dev:.3}", d * d * 4 / 1024);
            // ---- time per claim, one at a time on one thread, as a live search would run
            let tq = texts(&te[..te.len().min(60)], true);
            emb(&tq[..4])?;
            let p50 = |f: &mut dyn FnMut(usize)| {
                let v: Vec<f64> = (0..tq.len())
                    .map(|i| {
                        let t = Instant::now();
                        f(i);
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                percentile(&v, 50.0)
            };
            let mut one = vec![];
            let embed_ms = p50(&mut |i| one = emb(&tq[i..i + 1]).unwrap());
            let search_ms = p50(&mut |_| drop(std::hint::black_box(rank(&dense(&ad.apply(&one))))));
            let bm25_ms = p50(&mut |i| drop(std::hint::black_box(rank(&bm.scores(&tq[i])))));
            println!("one claim: embed {embed_ms:.1} ms, adapter and search {search_ms:.2} ms, bm25 {bm25_ms:.2} ms");
            if time_only {
                let t = serde_json::json!({"embed_ms":embed_ms,"search_ms":search_ms,"bm25_ms":bm25_ms,"adapter_apply_us":apply_us,"adapter_train_s":ts});
                return save(&format!("time_{name}.json"), &t);
            }
            let mut rows = vec![];
            for plain in if test.is_some() { vec![true] } else { vec![false, true] } {
                let tx = texts(&te, plain);
                let qe = emb(&tx)?;
                let (rw, rms) = if rewrite {
                    let sys = "Rewrite the policyholder's message as one sentence in the formal language an insurance policy would use for this situation. Use the technical terms a policy clause would contain. Output only that sentence.";
                    let o = rt.block_on(llm.many(
                        &tx.iter().map(|x| (sys.to_string(), x.clone())).collect::<Vec<_>>(),
                        16,
                        &Opts { max_tokens: 90, ..Default::default() },
                    ))?;
                    (
                        Some(o.iter().map(|x| x.text.clone()).collect::<Vec<_>>()),
                        percentile(&o.iter().map(|x| x.ms).collect::<Vec<_>>(), 50.0),
                    )
                } else {
                    (None, 0.0)
                };
                let re = rw.as_ref().map(|r| emb(r)).transpose()?;
                let mut sys: Vec<(&str, Vec<usize>)> = vec![];
                let mut run = |n: &'static str, f: &(dyn Fn(usize) -> Vec<usize> + Sync)| {
                    let v: Vec<usize> = (0..te.len()).into_par_iter().map(|i| rk(&f(i), te[i].family)).collect();
                    sys.push((n, v));
                };
                let n = cs.len();
                run("bm25", &|i| rank(&bm.scores(&tx[i])));
                run("dense", &|i| rank(&dense(&at(&qe, i))));
                run("hybrid", &|i| rrf(&[rank(&bm.scores(&tx[i])), rank(&dense(&at(&qe, i)))], n));
                run("dense+adapter", &|i| rank(&dense(&ad.apply(&qe[i * d..(i + 1) * d]))));
                run("hybrid+adapter", &|i| {
                    rrf(&[rank(&bm.scores(&tx[i])), rank(&dense(&ad.apply(&qe[i * d..(i + 1) * d])))], n)
                });
                if let (Some(rw), Some(re)) = (&rw, &re) {
                    run("dense+rewrite", &|i| {
                        let mut v = at(&qe, i);
                        v.iter_mut().zip(&re[i * d..]).for_each(|(a, b)| *a += b);
                        rank(&dense(&v))
                    });
                    run("rewrite+adapter", &|i| {
                        let mut v = ad.apply(&qe[i * d..(i + 1) * d]);
                        v.iter_mut().zip(ad.apply(&re[i * d..(i + 1) * d])).for_each(|(a, b)| *a += b);
                        rank(&dense(&v))
                    });
                    let _ = rw;
                }
                // ---- compressed clause vectors, same adapter
                let sc = 127.0 / docs.iter().fold(0f32, |m, x| m.max(x.abs()));
                let mut i8s = vec![0i8; docs.len()];
                quantize_i8(&docs, sc, &mut i8s);
                let bits: Vec<Vec<u64>> = docs.chunks(d).map(binarize).collect();
                run("adapter int8", &|i| {
                    let mut z = vec![0i8; d];
                    quantize_i8(&ad.apply(&qe[i * d..(i + 1) * d]), sc, &mut z);
                    rank(&(0..n).map(|j| dot_i8(&z, &i8s[j * d..(j + 1) * d]) as f32).collect::<Vec<_>>())
                });
                run("adapter 1-bit", &|i| {
                    let z = binarize(&ad.apply(&qe[i * d..(i + 1) * d]));
                    rank(&bits.iter().map(|b| -(hamming(&z, b) as f32)).collect::<Vec<_>>())
                });
                run("adapter 1-bit+int8", &|i| {
                    let v = ad.apply(&qe[i * d..(i + 1) * d]);
                    let z = binarize(&v);
                    let mut o = rank(&bits.iter().map(|b| -(hamming(&z, b) as f32)).collect::<Vec<_>>());
                    let mut q8 = vec![0i8; d];
                    quantize_i8(&v, sc, &mut q8);
                    o[..100].sort_by_key(|j| -dot_i8(&q8, &i8s[j * d..(j + 1) * d]));
                    o
                });
                println!(
                    "\n{} wording, {} held-out claims{}",
                    if plain { "PLAIN" } else { "CLOSE" },
                    te.len(),
                    if rewrite { format!(", rewrite p50 {rms:.0} ms at 16 concurrent") } else { String::new() }
                );
                let base = sys.iter().find(|x| x.0 == "dense").unwrap().1.clone();
                for (s, v) in &sys {
                    let m = |f: &dyn Fn(usize) -> f64| {
                        cluster_bootstrap(&v.iter().map(|x| vec![f(*x)]).collect::<Vec<_>>(), 4000, 3)
                    };
                    let (h1, h5, mrr) =
                        (m(&|r| (r <= 1) as u8 as f64), m(&|r| (r <= 5) as u8 as f64), m(&|r| 1.0 / r as f64));
                    let df = cluster_bootstrap(
                        &v.iter()
                            .zip(&base)
                            .map(|(a, b)| vec![(*a <= 5) as u8 as f64 - (*b <= 5) as u8 as f64])
                            .collect::<Vec<_>>(),
                        4000,
                        3,
                    );
                    println!("  {s:19} R@1 {:.3}  R@5 {:.3} [{:.3}, {:.3}]  MRR {:.3}  | R@5 vs dense {:+.3} [{:+.3}, {:+.3}]", h1.0, h5.0, h5.1, h5.2, mrr.0, df.0, df.1, df.2);
                    rows.push(serde_json::json!({"model":name,"wording":if plain {"plain"} else {"close"},"system":s,"r1":h1,"r5":h5,"mrr":mrr,"delta_r5":df,"ranks":v}));
                }
            }
            save(
                &format!("eval_{}{name}.json", if test.is_some() { "shift_" } else { "" }),
                &serde_json::json!({"model":name,"adapter_train_s":ts,"adapter_kb":d * d * 4 / 1024,"test_claims":te.len(),"train_claims":tr.len(),"clauses":cs.len(),"rows":rows}),
            )?;
        }
    }
    Ok(())
}
