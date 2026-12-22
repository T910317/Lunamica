//! Explicit lab options, never inherited from the environment.
pub(super) fn valid(value: &str) -> bool {
    if value == "census" {
        return true;
    }
    if value.len() > 128 {
        return false;
    }
    let value = match value.split_once('@') {
        None => value,
        Some((base, "3" | "5" | "7")) => base,
        _ => return false,
    };
    let number = |s: &str| {
        if s.bytes().all(|c| c.is_ascii_digit()) {
            s.parse::<usize>().ok()
        } else {
            None
        }
    };
    let mut fields = value.splitn(4, '/');
    let (
        Some("shadow" | "cpu" | "split" | "shadow-sg" | "split-sg"),
        Some(rows),
        Some(min),
        Some(pairs),
    ) = (
        fields.next(),
        fields.next().and_then(number),
        fields.next().and_then(number),
        fields.next(),
    )
    else {
        return false;
    };
    if (!(64..=512).contains(&rows) && !matches!(rows, 1024 | 1536 | 2048))
        || rows % 16 != 0
        || !(1..=rows).contains(&min)
    {
        return false;
    }
    let mut seen = [false; 40];
    for (i, pair) in pairs.split(',').enumerate() {
        let Some((l, e)) = pair.split_once(':') else {
            return false;
        };
        let (Some(l), Some(e)) = (number(l), number(e)) else {
            return false;
        };
        if i >= 8 || l >= seen.len() || e >= 256 || seen[l] {
            return false;
        }
        seen[l] = true;
    }
    true
}

#[test]
fn ht35_multi_block_and_gain() {
    for v in [
        "split/2048/512/6:35@5",
        "shadow/1536/1/1:0",
        "split/512/32/0:3,1:55@7",
    ] {
        assert!(valid(v));
    }
    for v in [
        "split/256/1/1:0@1",
        "split/1023/1/0:0",
        "split/2049/512/6:35",
        "split/2048/512/6:35@7@3",
        "shadow/2048/32/0:1@",
        "census@3",
        "split/512/1/0:7@0",
    ] {
        assert!(!valid(v));
    }
}
