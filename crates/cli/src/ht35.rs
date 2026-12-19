//! Explicit lab options, never inherited from the environment.
pub(super) fn valid(value: &str) -> bool {
    if value == "census" {
        return true;
    }
    if value.len() > 128 {
        return false;
    }
    let number = |s: &str| {
        if s.bytes().all(|c| c.is_ascii_digit()) {
            s.parse::<usize>().ok()
        } else {
            None
        }
    };
    let mut fields = value.splitn(4, '/');
    let (Some("shadow" | "split"), Some(rows), Some(min), Some(pairs)) = (
        fields.next(),
        fields.next().and_then(number),
        fields.next().and_then(number),
        fields.next(),
    ) else {
        return false;
    };
    if !(64..=512).contains(&rows) || rows % 16 != 0 || !(1..=rows).contains(&min) {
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
