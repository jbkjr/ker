// Rust (-O) reference baselines for Ker v1.0 adversarial benchmark harness.
// Covers:
//   - Suite 1: Array::sort (`slice::sort`, stable driftsort/timsort)
//   - Suite 2: List::sort (`Vec` sort reference)
//   - Suite 3: Dict[Int, Int] & Dict[String, Int] (`HashMap`)
//   - Suite 4: SortedDict[Int, Int] & SortedDict[String, Int] (`BTreeMap`)
//   - Suite 6c: Red-Black / ordered set (`BTreeSet`)
//   - Suite 7: Multi-core 1/2/4/8-thread scaling (`std::thread::scope`)

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::time::Instant;

#[inline]
fn sm_mix(x: u64) -> u64 {
    let z1 = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z2 = (z1 ^ (z1 >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z2 ^ (z2 >> 31)
}

fn gen_array(n: usize, dist: u32) -> Vec<i64> {
    let mut out = Vec::with_capacity(n);
    let mut st: u64 = 123_456_789;
    for i in 0..n {
        st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let r = (sm_mix(st) >> 1) as i64;
        let v = match dist {
            0 => r,
            1 => i as i64,
            2 => (n - i) as i64,
            _ => r % 16,
        };
        out.push(v);
    }
    out
}

fn array_checksum(xs: &[i64]) -> (i64, bool) {
    let mut acc: u64 = 0;
    let mut ok = true;
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 && xs[i - 1] > v {
            ok = false;
        }
        acc = acc.wrapping_add((v as u64).wrapping_mul(((i & 7) + 1) as u64));
    }
    (acc as i64, ok)
}

fn gen_dict_int_keys(n: usize, adversarial: bool) -> Vec<i64> {
    let mut ks = Vec::with_capacity(n);
    let mut st: u64 = 987_654_321;
    for i in 0..n {
        if adversarial {
            ks.push((((i as u64) + 1).wrapping_shl(32)) as i64);
        } else {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            ks.push((sm_mix(st) >> 1) as i64);
        }
    }
    ks
}

fn gen_dict_str_keys(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("key_{i}_v10")).collect()
}

fn gen_sdict_str_keys(n: usize) -> Vec<String> {
    let mut ks = Vec::with_capacity(n);
    let mut st: u64 = 987_654_321;
    for i in 0..n {
        st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let r = (sm_mix(st) >> 1) as i64;
        ks.push(format!("user/acct_{}/k{i}", r % 1_000_000));
    }
    ks
}

fn compute_item(seed: i64, iters: i64) -> i64 {
    let mut x = (seed as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    for i in 0..iters {
        x = sm_mix(x).wrapping_add(i as u64);
    }
    x as i64
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <array_sort|dict|sorted_dict|rb_set|par_map> <n> [ops_or_iters]", args[0]);
        std::process::exit(2);
    }
    let mode = args[1].as_str();
    let n: usize = args[2].parse().unwrap();
    let arg3: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(n);

    match mode {
        "array_sort" => {
            for (dist, name) in [(0, "random"), (1, "sorted"), (2, "reverse"), (3, "duplicates")] {
                let mut xs = gen_array(n, dist);
                let t0 = Instant::now();
                xs.sort();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let (chk, ok) = array_checksum(&xs);
                println!("BENCH case=rust_slice_sort_{name} n={n} elapsed_ms={ms:.3} ok={ok} checksum={chk}");
            }
        }
        "dict" => {
            let ops = arg3;
            for (adv, tag) in [(false, "random"), (true, "adversarial")] {
                let keys = gen_dict_int_keys(n, adv);
                let t0 = Instant::now();
                let mut m: HashMap<i64, i64> = HashMap::new();
                for (i, &k) in keys.iter().enumerate() {
                    m.insert(k, (i as i64) + 1);
                }
                let ins_ms = t0.elapsed().as_secs_f64() * 1e3;
                println!("BENCH case=rust_hashmap_int_insert_{tag} n={n} elapsed_ms={ins_ms:.3} len={} checksum={}", m.len(), m.len());

                let t1 = Instant::now();
                let mut lsum: i64 = 0;
                for j in 0..n {
                    let idx = (j * 997 + 13) % n;
                    lsum = lsum.wrapping_add(*m.get(&keys[idx]).unwrap_or(&0));
                }
                let get_ms = t1.elapsed().as_secs_f64() * 1e3;
                println!("BENCH case=rust_hashmap_int_lookup_{tag} n={n} elapsed_ms={get_ms:.3} checksum={lsum}");

                if !adv {
                    let t2 = Instant::now();
                    for u in 0..ops {
                        let idx = (u * 997 + 1) % n;
                        m.insert(keys[idx], (u as i64) + 7);
                    }
                    let u_ms = t2.elapsed().as_secs_f64() * 1e3;
                    let mut usum: i64 = 0;
                    for &k in &keys {
                        usum = usum.wrapping_add(*m.get(&k).unwrap_or(&0));
                    }
                    println!("BENCH case=rust_hashmap_int_overwrite n={n} ops={ops} elapsed_ms={u_ms:.3} checksum={usum}");
                }
            }

            let skeys = gen_dict_str_keys(n);
            let t0 = Instant::now();
            let mut sm: HashMap<String, i64> = HashMap::new();
            for (i, k) in skeys.iter().enumerate() {
                sm.insert(k.clone(), (i as i64) + 1);
            }
            let ins_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_hashmap_str_insert n={n} elapsed_ms={ins_ms:.3} len={} checksum={}", sm.len(), sm.len());

            let t1 = Instant::now();
            let mut lsum: i64 = 0;
            for j in 0..n {
                let idx = (j * 997 + 13) % n;
                lsum = lsum.wrapping_add(*sm.get(&skeys[idx]).unwrap_or(&0));
            }
            let get_ms = t1.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_hashmap_str_lookup n={n} elapsed_ms={get_ms:.3} checksum={lsum}");

            let t2 = Instant::now();
            for u in 0..ops {
                let idx = (u * 997 + 1) % n;
                sm.insert(skeys[idx].clone(), (u as i64) + 7);
            }
            let u_ms = t2.elapsed().as_secs_f64() * 1e3;
            let mut usum: i64 = 0;
            for k in &skeys {
                usum = usum.wrapping_add(*sm.get(k).unwrap_or(&0));
            }
            println!("BENCH case=rust_hashmap_str_overwrite n={n} ops={ops} elapsed_ms={u_ms:.3} checksum={usum}");
        }
        "sorted_dict" => {
            let keys = gen_dict_int_keys(n, false);
            let t0 = Instant::now();
            let mut m: BTreeMap<i64, i64> = BTreeMap::new();
            for (i, &k) in keys.iter().enumerate() {
                m.insert(k, (i as i64) + 1);
            }
            let ins_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_btreemap_int_insert n={n} elapsed_ms={ins_ms:.3} len={} checksum={}", m.len(), m.len());

            let t1 = Instant::now();
            let mut lsum: i64 = 0;
            for j in 0..n {
                let idx = (j * 997 + 13) % n;
                lsum = lsum.wrapping_add(*m.get(&keys[idx]).unwrap_or(&0));
            }
            let get_ms = t1.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_btreemap_int_lookup n={n} elapsed_ms={get_ms:.3} checksum={lsum}");

            let t2 = Instant::now();
            let mut isum: u64 = 0;
            for (idx, (_, &v)) in m.iter().enumerate() {
                isum = isum.wrapping_add((v as u64).wrapping_mul(((idx & 7) + 1) as u64));
            }
            let it_ms = t2.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_btreemap_int_iterate n={n} elapsed_ms={it_ms:.3} checksum={}", isum as i64);

            let skeys = gen_sdict_str_keys(n);
            let t3 = Instant::now();
            let mut sm: BTreeMap<String, i64> = BTreeMap::new();
            for (i, k) in skeys.iter().enumerate() {
                sm.insert(k.clone(), (i as i64) + 1);
            }
            let sins_ms = t3.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_btreemap_str_insert n={n} elapsed_ms={sins_ms:.3} len={} checksum={}", sm.len(), sm.len());

            let t4 = Instant::now();
            let mut slsum: i64 = 0;
            for j in 0..n {
                let idx = (j * 997 + 13) % n;
                slsum = slsum.wrapping_add(*sm.get(&skeys[idx]).unwrap_or(&0));
            }
            let sget_ms = t4.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_btreemap_str_lookup n={n} elapsed_ms={sget_ms:.3} checksum={slsum}");

            let t5 = Instant::now();
            let mut sisum: u64 = 0;
            for (idx, (_, &v)) in sm.iter().enumerate() {
                sisum = sisum.wrapping_add((v as u64).wrapping_mul(((idx & 7) + 1) as u64));
            }
            let sit_ms = t5.elapsed().as_secs_f64() * 1e3;
            println!("BENCH case=rust_btreemap_str_iterate n={n} elapsed_ms={sit_ms:.3} checksum={}", sisum as i64);
        }
        "rb_set" => {
            let mut ks = Vec::with_capacity(n);
            let mut st: u64 = 42_424_242;
            for _ in 0..n {
                st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
                ks.push((sm_mix(st) >> 1) as i64);
            }
            let t0 = Instant::now();
            let mut set = BTreeSet::new();
            for &k in &ks {
                set.insert(k);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut acc: u64 = 0;
            for (idx, &v) in set.iter().enumerate() {
                acc = acc.wrapping_add((v as u64).wrapping_mul(((idx & 7) + 1) as u64));
            }
            println!("BENCH case=rust_btreeset n={n} elapsed_ms={ms:.3} count={} checksum={}", set.len(), acc as i64);
        }
        "par_map" => {
            let iters = arg3 as i64;
            let xs: Vec<i64> = (1..=(n as i64)).collect();
            for threads in [1usize, 2, 4, 8] {
                let t0 = Instant::now();
                let mut out = vec![0i64; n];
                let chunk = n.div_ceil(threads).max(1);
                std::thread::scope(|s| {
                    for (ci, slice) in out.chunks_mut(chunk).enumerate() {
                        let start = ci * chunk;
                        let inp = &xs[start..(start + slice.len())];
                        s.spawn(move || {
                            for (dst, &v) in slice.iter_mut().zip(inp.iter()) {
                                *dst = compute_item(v, iters);
                            }
                        });
                    }
                });
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut chk: u64 = 0;
                for (i, &v) in out.iter().enumerate() {
                    chk ^= (v as u64).wrapping_mul((i as u64) + 1);
                }
                println!("BENCH case=rust_threads_{threads}t threads={threads} n={n} iters={iters} elapsed_ms={ms:.3} checksum={}", chk as i64);
            }
        }
        _ => {
            eprintln!("unknown mode: {mode}");
            std::process::exit(2);
        }
    }
}
