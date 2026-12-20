"""Recompute HT36 summaries from recorded numbers. Doesn't load model weights."""
import csv
import math
from pathlib import Path
from statistics import median
from itertools import product

from route import pairs, replay, require

HERE = Path(__file__).resolve().parent
MODELS = ("0.8B", "4B")
LENGTHS = (128, 176, 192, 256, 320, 384, 448, 512, 1024, 2048, 4096, 8192)


def read_rows(file):
    with (HERE / file).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def consistent(n, ms, rate):
    # The backend prints both numbers to one decimal. The product of
    # the two rounding intervals must contain the exact token count.
    if not (math.isfinite(ms) and math.isfinite(rate) and ms > .05 and rate > .05):
        return False
    return (ms - .05) * (rate - .05) <= 1000 * n <= (ms + .05) * (rate + .05)


def matrix():
    data = pairs(HERE / "pairs.csv")
    require(set(data) == set(product(MODELS, LENGTHS, range(3))), "missing paired data")
    for model in MODELS:
        print(model, "prefill, tok/s. Last column is an experiment suggestion only.")
        for n in LENGTHS:
            group = [data[model, n, i] for i in range(3)]
            for item in group:
                require(0 <= int(item["dispatched_rows"]) <= n, "bad profile")
                for mode in ("gpu", "hf4"):
                    ms, rate = item[mode + "_ms"], float(item[mode + "_pf"])
                    require(consistent(n, ms, rate),
                            "inconsistent prefill accounting")
            card = replay(data, model, n)
            require(card["automatic"] is False, "offline replay must never change placement")
            rates = [median(float(r[m + "_pf"]) for r in group) for m in ("gpu", "hf4")]
            print(f"{n:5d} {rates[0]:8.1f} {rates[1]:8.1f} {card['advice']}")


def long_read():
    rows = read_rows("long.csv")
    expected = set(product(MODELS, range(9851, 9857), ("gpu", "hf4", "mlx")))
    expected.update(("1.2B", seed, "mlx") for seed in range(9851, 9854))
    index = {(r["model"], int(r["seed"]), r["mode"]): r for r in rows}
    require(set(index) == expected and len(index) == len(rows), "missing or repeated long runs")
    for (model, seed, mode), row in index.items():
        for prompt in ("cold", "follow"):
            t = float(row[prompt + "_s"])
            n = int(row[prompt + "_tokens"])
            ref = index[model, seed, "mlx"]
            require(0 < t < 300 and 30000 < n < 40000 and n == int(ref[prompt + "_tokens"]),
                    "inconsistent long prompt")
            require(row[prompt + "_ok"] in ("0", "1"), "bad exact-match result")
            require(row[prompt + "_hit"] == ("" if mode == "mlx" else "0"), "unexpected hit")
        for d in ("decode0", "decode1"):
            require(row[d + "_n"] == "192" and 0 < float(row[d + "_s"]) < 60,
                    "not a complete generation")
    for model in (*MODELS, "1.2B"):
        for mode in ("gpu", "hf4", "mlx"):
            source = [r for r in rows if r["model"] == model and r["mode"] == mode]
            if not source:
                continue
            first, second = (median(float(r[p + "_s"]) for r in source) for p in ("cold", "follow"))
            decode = median(191 / float(r[p + "_s"]) for r in source for p in ("decode0", "decode1"))
            passed = sum(int(r[p + "_ok"]) for p in ("cold", "follow") for r in source)
            print(f"{model} {mode:3s} first {first:.3f}s, follow {second:.3f}s, "
                  f"decode {decode:.1f} tok/s, exact {passed}/{len(source) * 2}")


def corrected_read():
    base = {(int(r["seed"]), r["mode"]): r for r in read_rows("long.csv") if r["model"] == "0.8B"}
    rows = read_rows("dense.csv")
    keys = {(int(r["seed"]), r["mode"]) for r in rows}
    require(len(rows) == 12 and keys == set(product(range(9851, 9857), ("gpu", "hf4"))),
            "missing dense repeat")
    for mode in ("gpu", "hf4"):
        group = [r for r in rows if r["mode"] == mode]
        wins, lost = 0, 0
        for r in group:
            for p in ("cold", "follow"):
                require(r[p + "_ok"] in ("0", "1") and r[p + "_hit"] == "0" and
                        0 < float(r[p + "_s"]) < 300, "invalid dense read")
                ok = r[p + "_ok"] == "1"
                wins += ok
                lost += not ok and base[int(r["seed"]), "mlx"][p + "_ok"] == "1"
        dt = [float(r[f"decode{i}_s"]) for r in group for i in (0, 1)]
        require(all(0 < x < 60 for x in dt), "bad decode interval")
        ttft = median(float(r["cold_s"]) for r in group)
        rate = median(191 / v for v in dt)
        print(f"0.8B research {mode} first {ttft:.3f}s, decode {rate:.1f} tok/s, "
              f"exact {wins}/12, missed {lost} compared with MLX")

    trace = read_rows("layers.csv")
    require([int(row["tokens"]) for row in trace] == [29, 1497, 37923], "missing layer probes")
    for row in trace:
        require(row["before_embedding"] == row["probe_embedding"], "inconsistent token embedding")
        require(0 <= float(row["probe_block0"]) < float(row["before_block0"]), "check first layer")
        require(row["probe_first"] == row["mlx_first"], "check first prediction")
    print("3 last-row checks from the separate diagnostic build, not timing samples")


def repeat_matrix():
    rows = read_rows("retest.csv")
    keys = {(r["model"], int(r["tokens"]), int(r["round"])) for r in rows}
    require(keys == set(product(MODELS, (176, 256, 384, 512, 8192), range(3))) and
            len(rows) == len(keys), "incomplete timing replication")
    for r in rows:
        n = int(r["tokens"])
        require(int(r["generation"]) == (64 if n in (256, 384) else 192), "generation length")
        for m in ("gpu", "hf4"):
            ms, rate = float(r[m + "_ms"]), float(r[m + "_pf"])
            require(consistent(n, ms, rate),
                    "invalid replication")
    for model in MODELS:
        group = [r for r in rows if r["model"] == model and int(r["tokens"]) == 8192]
        print(model, "research 8K median GPU, HF4",
              [median(float(r[m + "_pf"]) for r in group) for m in ("gpu", "hf4")])


def four_lane():
    rows = read_rows("cache.csv")
    by_arm = {}
    for row in rows:
        version, model, mode = row["version"], row["model"], row["mode"]
        window, lines, seed, mark, scope = (int(row[x]) for x in ("window", "lines", "seed", "mark", "scoped"))
        require(0 <= int(row["correct"]) <= 12 and mark in (0, 1) and scope in (0, 1), "bad result")
        require(0 <= int(row["hit1"]) <= 4 and 0 <= int(row["hit2"]) <= 4, "bad hit count")
        require(0 < int(row["prefix_tokens"]) < window * 4, "bad prefix sum")
        times = [float(row["time" + str(i)]) for i in range(3)]
        total = float(row["total_s"])
        require(all(0 < x < 300 for x in times) and abs(sum(times) - total) < .25, "check makespan")
        key = version, model, mode, window, lines, seed, mark, scope
        require(key not in by_arm, "duplicate session")
        by_arm[key] = row
    for model, mode in (("4B", "hf4"), ("4B", "gpu"), ("0.8B", "gpu")):
        for scoped in (0, 1):
            seeds = [9851, 11627, 20077] if mode == "hf4" else [9851]
            q = [by_arm["r2", model, mode, 131072, 530, seed, 1, scoped] for seed in seeds]
            hits = sum(int(r["hit1"]) + int(r["hit2"]) for r in q)
            passed = sum(int(r["correct"]) for r in q)
            total = median(float(r["total_s"]) for r in q)
            cold = median(float(r["time0"]) for r in q)
            print(f"{model} {mode} scope={scoped} median {total:.3f}s, first wave {cold:.3f}s, "
                  f"hits {hits}/{8*len(q)}, exact {passed}/{12*len(q)}")
            for seed in seeds:
                key = "r2", model, mode, 131072, 530, seed, 1
                require(by_arm[key + (0,)]["prefix_tokens"] == by_arm[key + (1,)]["prefix_tokens"],
                        "different input size across arms")
    require(len(rows) == 18, "missing boundary control")


def quality():
    rows = read_rows("quality.csv")
    keys = {(r["model"], r["variant"], r["mode"]) for r in rows}
    expected = set(product(MODELS, ("orig", "r2", "auto", "coldauto"), ("gpu", "hf4")))
    expected.update((m, "ref", "mlx") for m in MODELS)
    require(keys == expected and len(rows) == len(keys), "incomplete quality matrix")
    tasks = ("slice", "sum", "copy", "dict", "calendar", "rounds", "tw-copy", "tw-edit",
             "seat", "show", "show2", "seat2")
    for row in rows:
        values = [row[t] for t in tasks]
        valid = values[8:] if row["variant"] in ("auto", "coldauto") else (
            values[:8] if row["variant"] == "ref" else values)
        require(all(x in ("0", "1", "http400") for x in valid) and
                values.count("") == len(values) - len(valid), "bad quality result")
        print(row["model"], row["variant"], row["mode"], "exact", valid.count("1"),
              "/", len(valid), "API rejects", valid.count("http400"))


def optional_models():
    aux = read_rows("other.csv")
    check = read_rows("other-text.csv")
    extras = ("Gemma E2B", "Gemma E4B")
    expected = set(product(extras, range(9851, 9854)))
    require({(r["model"], int(r["seed"])) for r in aux} == expected and len(aux) == 6,
            "incomplete auxiliary measurement")
    require(len(check) == 3 and {r["model"] for r in check} == {*extras, "LFM 1.2B"},
            "missing reference text checks")
    for r in check:
        scores = [v for k, v in r.items() if k != "model"]
        require(len(scores) == 8 and set(scores) <= {"0", "1"}, "bad auxiliary score")
        print("MLX-LM", r["model"], "strict text", scores.count("1"), "/ 8")
    for model in extras:
        rows = [r for r in aux if r["model"] == model]
        intervals = []
        for r in rows:
            for p in ("cold", "follow"):
                require(30000 < int(r[p + "_n"]) < 40000 and 0 < float(r[p + "_s"]) < 300
                        and r[p + "_ok"] in ("0", "1"), "bad auxiliary retrieval")
            for d in ("decode0", "decode1"):
                require(0 < int(r[d + "_gen"]) <= 192, "bad auxiliary generation")
                if r[d + "_s"]:
                    require(int(r[d + "_gen"]) == 192 and 0 < float(r[d + "_s"]) < 60,
                            "bad auxiliary interval")
                    intervals.append(191 / float(r[d + "_s"]))
        passed = sum(int(r[label]) for r in rows for label in ("cold_ok", "follow_ok"))
        print("MLX-LM", model, "median first", round(median(float(r["cold_s"]) for r in rows), 3),
              "exact", passed, "/ 6, full writing samples", len(intervals),
              "median tok/s", round(median(intervals), 2) if intervals else "n/a")


if __name__ == "__main__":
    matrix()
    long_read()
    corrected_read()
    repeat_matrix()
    four_lane()
    quality()
    optional_models()
