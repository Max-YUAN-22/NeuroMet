"""Summarize the released cardiac figure tables using only the standard library."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean


def rows(filename):
    with Path(__file__).with_name(filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def average(table, key):
    return mean(float(row[key]) for row in table)


def main():
    selection = rows("Fig_1-weight-selection.csv")
    targets = rows("Fig_1-targets.csv")
    contrasts = rows("Fig_1-contrasts.csv")
    print("Washington training and paired comparisons in Sydney")
    for mode in ("positive", "negative"):
        candidates = [r for r in selection if r["mode"] == mode]
        chosen, = [r for r in candidates if r["selected"] == "True"]
        if float(chosen["penalized_loss"]) != min(float(r["penalized_loss"]) for r in candidates):
            raise ValueError(f"{mode} selected weight does not minimize the recorded loss")
        panel = [r for r in targets if r["mode"] == mode]
        ridge = average(panel, "rho_ridge")
        fusion = average(panel, "rho_fusion")
        print(f"\n{mode.capitalize()} ions: {chosen['fitting_donors']} training donors, "
              f"selected weight {chosen['kernel_weight']}, {len(panel)} external targets")
        print(f"  Mean Spearman rho: Ridge {ridge:.4f}, fusion {fusion:.4f}")
        for contrast in (r for r in contrasts if r["mode"] == mode):
            is_ridge = contrast["contrast"] == "ridge"
            comparator = "Ridge" if is_ridge else f"RNA {contrast['control'].upper()} kernel"
            effect = fusion - (ridge if is_ridge else average(panel, "rho_control"))
            if not isclose(effect, float(contrast["delta"]), abs_tol=1e-10):
                raise ValueError(f"{mode} per-target scores disagree with the recorded contrast")
            print(f"  Fusion minus {comparator}: {effect:+.4f} "
                  f"(stored paired 95% CI {float(contrast['lo95']):+.4f} "
                  f"to {float(contrast['hi95']):+.4f}; {contrast['donors']} donors)")

    strata = rows("Extended_Data_Fig_1-source.csv")
    pooled = average(strata, "pooled_spearman_rho")
    between = average(strata, "between_stratum_contribution")
    within = average(strata, "within_stratum_contribution")
    if not isclose(between + within, pooled, abs_tol=1e-10):
        raise ValueError("Mean stratum contributions do not sum to the pooled correlation")
    centered = average(strata, "stratum_centred_rank_correlation")
    draws = sum(int(r["permutation_count"]) for r in rows("Extended_Data_Fig_1-null.csv"))
    print("\nExploratory Sydney age-by-sex diagnostic (positive ions)")
    print(f"  Pooled rho {pooled:.4f} = between {between:.4f} + within {within:.4f}")
    print(f"  Stratum-centred rank correlation: {centered:.4f}")
    print(f"  Permutations in histogram: {draws:,}")


if __name__ == "__main__":
    main()
