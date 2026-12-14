//! Turn eCFR XML (federal flood and crop insurance policies, public domain) into addressable clauses.
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Clause {
    pub id: usize,
    pub policy: String,
    pub path: String,
    pub text: String,
    /// Clauses with near-identical wording share a family.
    pub family: usize,
}
impl Clause {
    pub fn full(&self) -> String {
        format!("{} > {}\n{}", self.policy, self.path, self.text)
    }
    pub fn words(&self) -> usize {
        self.text.split_whitespace().count()
    }
}

fn strip(s: &str) -> String {
    let mut o = String::new();
    let mut tag = false;
    for c in s.chars() {
        match c {
            '<' => tag = true,
            '>' => tag = false,
            _ if !tag => o.push(c),
            _ => {}
        }
    }
    let mut r = String::new();
    let mut x = o.as_str();
    while let Some(i) = x.find('&') {
        r.push_str(&x[..i]);
        x = &x[i..];
        if let Some(e) = x.find(';').filter(|e| *e < 10) {
            let n = &x[1..e];
            let c = n.strip_prefix("#x").and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32).or(
                match n {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    _ => None,
                },
            );
            r.push(c.unwrap_or(' '));
            x = &x[e + 1..];
        } else {
            r.push('&');
            x = &x[1..];
        }
    }
    r.push_str(x);
    r.split_whitespace().collect::<Vec<_>>().join(" ")
}
/// List level from the marker: crop policies use (a) (1) (i); flood policies use A. 1. a.
fn level(t: &str) -> Option<(u8, String)> {
    let m = t.split_whitespace().next()?;
    let core = m.trim_matches(|c| c == '(' || c == ')' || c == '.');
    if core.is_empty() || core.len() > 5 {
        return None;
    }
    let paren = m.starts_with('(');
    if !paren && !m.ends_with('.') {
        return None;
    }
    let digit = core.bytes().all(|b| b.is_ascii_digit());
    let low = core.len() == 1 && core.as_bytes()[0].is_ascii_lowercase();
    let up = core.len() == 1 && core.as_bytes()[0].is_ascii_uppercase();
    let l = match (paren, digit, low, up) {
        (true, _, true, _) => 1,
        (true, true, ..) => 2,
        (true, ..) => 3,
        (false, _, _, true) => 1,
        (false, true, ..) => 2,
        (false, _, true, _) => 3,
        _ => return None,
    };
    Some((l, core.into()))
}
fn title(policy: &str) -> String {
    let t = policy.trim_end_matches('.');
    let t = t.split_once(' ').map_or(t, |x| if x.0.starts_with(|c: char| c.is_ascii_digit()) { x.1 } else { t });
    let mut c = t.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().collect::<String>() + c.as_str())
}

pub fn load(flood: &str, crop: &str) -> Vec<Clause> {
    let mut out: Vec<Clause> = vec![];
    for (src, is_flood) in [(flood, true), (crop, false)] {
        let div = if is_flood { "<DIV9" } else { "<DIV8" };
        for part in src.split(div).skip(1) {
            let head = part
                .find("<HEAD>")
                .map(|i| strip(&part[i + 6..i + part[i..].find("</HEAD>").unwrap_or(6)]))
                .unwrap_or_default();
            let policy = if is_flood {
                let l = part.to_lowercase();
                let w = l.find("dwelling form").unwrap_or(usize::MAX);
                let g = l.find("general property form").unwrap_or(usize::MAX);
                let r = l.find("residential condominium building association").unwrap_or(usize::MAX);
                if r < w && r < g {
                    "Flood insurance, condominium association form"
                } else if g < w {
                    "Flood insurance, general property form"
                } else {
                    "Flood insurance, dwelling form"
                }
                .to_string()
            } else if head.contains("457.8 ") {
                "Common crop insurance policy, basic provisions".into()
            } else if head.to_lowercase().contains("provisions") || head.to_lowercase().contains("endorsement") {
                title(head.trim_start_matches(['§', ' ']))
            } else {
                continue;
            };
            let (mut sec, mut lines): (String, Vec<(u8, String)>) = (String::new(), vec![]);
            let mut flush = |sec: &str, lines: &mut Vec<(u8, String)>| {
                group(&policy, sec, lines, &mut out);
                lines.clear();
            };
            let mut r = part;
            while let Some(i) = r.find('<') {
                let t = &r[i + 1..];
                let e = t.find(['>', ' ']).unwrap_or(0);
                let name = &t[..e];
                if matches!(name, "HD1" | "HD2" | "HD3" | "P" | "FP" | "FP-1" | "FP-2") {
                    let z = format!("</{name}>");
                    let s = t.find('>').unwrap_or(0) + 1;
                    let end = t.find(&z).unwrap_or(s);
                    let x = strip(&t[s..end.max(s)]);
                    if name.starts_with("HD") {
                        flush(&sec, &mut lines);
                        sec = x;
                    } else if !x.is_empty() {
                        lines.push((level(&x).map_or(0, |l| l.0), x));
                    }
                    r = &t[end.max(s)..];
                } else {
                    r = t;
                }
            }
            flush(&sec, &mut lines);
        }
    }
    out.retain(|c| !c.text.contains("[Reserved]"));
    for (i, c) in out.iter_mut().enumerate() {
        c.id = i;
    }
    families(&mut out);
    out
}
/// One clause per top-level item. Items over 220 words split at the next level and keep the lead-in sentence.
fn group(policy: &str, sec: &str, l: &[(u8, String)], out: &mut Vec<Clause>) {
    if l.is_empty() || sec.is_empty() {
        return;
    }
    let wc = |x: &[(u8, String)]| x.iter().map(|y| y.1.split_whitespace().count()).sum::<usize>();
    let join = |x: &[(u8, String)]| x.iter().map(|y| y.1.as_str()).collect::<Vec<_>>().join(" ");
    fn rec(
        l: &[(u8, String)],
        lvl: u8,
        lead: &str,
        emit: &mut dyn FnMut(String),
        wc: &dyn Fn(&[(u8, String)]) -> usize,
        join: &dyn Fn(&[(u8, String)]) -> String,
    ) {
        let mut i = 0;
        while i < l.len() {
            let mut j = i + 1;
            while j < l.len() && l[j].0 > lvl {
                j += 1;
            }
            let g = &l[i..j];
            let pre = if lead.is_empty() { String::new() } else { format!("{lead} ") };
            if wc(g) <= 220 || lvl >= 3 || g.len() == 1 {
                emit(format!("{pre}{}", join(g)));
            } else {
                let next = g[1..].iter().map(|x| x.0).min().unwrap_or(3).max(lvl + 1);
                let k = g[1..].iter().position(|x| x.0 >= next).map_or(g.len(), |p| p + 1);
                let head = join(&g[..k]);
                let short: String = head.split_whitespace().take(45).collect::<Vec<_>>().join(" ");
                rec(&g[k..], next, &format!("{pre}{short}"), emit, wc, join);
            }
            i = j;
        }
    }
    let mut buf: Option<String> = None;
    let p = out.len();
    let mut push = |t: String| {
        if t.split_whitespace().count() >= 12 {
            out.push(Clause { id: 0, policy: policy.into(), path: sec.into(), text: t, family: 0 });
        }
    };
    if wc(l) <= 220 {
        push(join(l));
    } else {
        let first = l.iter().position(|x| x.0 > 0).unwrap_or(l.len());
        if first > 0 {
            buf = Some(join(&l[..first]));
        }
        if let Some(b) = &buf {
            push(b.clone());
        }
        if first < l.len() {
            let lead = buf.filter(|b| b.split_whitespace().count() <= 40).unwrap_or_default();
            let m = l[first..].iter().map(|x| x.0).filter(|x| *x > 0).min().unwrap_or(1);
            rec(&l[first..], m, &lead, &mut push, &wc, &join);
        }
    }
    let _ = p;
}
pub fn shingles(t: &str) -> FxHashSet<String> {
    let w: Vec<String> =
        t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|x| x.len() > 1).map(String::from).collect();
    if w.len() < 3 {
        return w.into_iter().collect();
    }
    w.windows(3).map(|x| x.join(" ")).collect()
}
pub fn jaccard(a: &FxHashSet<String>, b: &FxHashSet<String>) -> f64 {
    let i = a.intersection(b).count() as f64;
    i / (a.len() + b.len()) as f64 * (1.0 / (1.0 - i / (a.len() + b.len()).max(1) as f64))
}
fn families(c: &mut [Clause]) {
    use rayon::prelude::*;
    let s: Vec<_> = c.iter().map(|x| shingles(&x.text)).collect();
    let n = c.len();
    let mut p: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], i: usize) -> usize {
        let mut i = i;
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let e: Vec<(usize, usize)> = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let s = &s;
            (i + 1..n).filter(move |j| jaccard(&s[i], &s[*j]) >= 0.6).map(move |j| (i, j))
        })
        .collect();
    for (a, b) in e {
        let (a, b) = (find(&mut p, a), find(&mut p, b));
        if a != b {
            p[a.max(b)] = a.min(b);
        }
    }
    for i in 0..n {
        c[i].family = find(&mut p, i);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jaccard_is_right() {
        let (a, b) = (shingles("the flood damaged the wall"), shingles("the flood damaged the roof"));
        assert!((jaccard(&a, &b) - 0.5).abs() < 1e-9);
        assert!((jaccard(&a, &a) - 1.0).abs() < 1e-9);
    }
    #[test]
    fn levels() {
        assert_eq!(level("(a) Any act").unwrap().0, 1);
        assert_eq!(level("2. Cash").unwrap().0, 2);
        assert!(level("Insurance is").is_none());
    }
}
