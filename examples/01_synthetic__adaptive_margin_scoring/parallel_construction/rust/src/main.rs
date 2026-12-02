//! SYNTHETIC EXAMPLE — NOT A REAL SUBMISSION
//! Pure-std Rust executable verification for "Adaptive Margin Scaling for Calibrated Binary Risk Scoring".

fn ams(p: f64, k: u32) -> f64 {
    let pk = p.powi(k as i32);
    let qk = (1.0 - p).powi(k as i32);
    pk / (pk + qk)
}

fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

fn ece_two_bin(n1: f64, p1: f64, y1: f64, n2: f64, p2: f64, y2: f64) -> f64 {
    let total = n1 + n2;
    (n1 * (p1 - y1).abs() + n2 * (p2 - y2).abs()) / total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ams_order_equivalence_and_log_odds_temperature_scaling() {
        let grid = [0.05, 0.12, 0.25, 0.37, 0.50, 0.63, 0.75, 0.88, 0.95];
        for k in [1_u32, 2, 3, 5] {
            let mut prev = 0.0_f64;
            for &p in &grid {
                let s = ams(p, k);
                assert!(s > prev, "AMS must be strictly increasing for k={k}");
                prev = s;
                // Exact log-odds equivalence to Platt / temperature scaling (T = 1/k, intercept = 0)
                let lhs = logit(s);
                let rhs = (k as f64) * logit(p);
                assert!(
                    (lhs - rhs).abs() < 1e-10,
                    "logit(AMS({p}; {k})) = {lhs} != {k}*logit({p}) = {rhs}"
                );
            }
        }
    }

    #[test]
    fn test_table1_confusion_matrix_arithmetic() {
        let tp = 48_u64;
        let fp = 12_u64;
        let tn = 118_u64;
        let fn_ = 22_u64;
        let table_n = tp + fp + tn + fn_;
        let abstract_n = 210_u64;
        assert_eq!(table_n, 200);
        assert_ne!(table_n, abstract_n);

        let precision = (tp as f64) / ((tp + fp) as f64);
        let sensitivity = (tp as f64) / ((tp + fn_) as f64);
        assert!((precision - 0.800).abs() < 1e-12);
        assert!((sensitivity - (48.0 / 70.0)).abs() < 1e-12);
        // Reported values 0.850 and 0.720 disagree with Table 1 cell counts
        assert!((precision - 0.850).abs() > 0.049);
        assert!((sensitivity - 0.720).abs() > 0.034);
    }

    #[test]
    fn test_theorem2_ece_counterexample_witness() {
        // Imbalanced 2-bin witness: n1 = 1 (p1 = y1 = 0.25), n2 = 3 (p2 = y2 = 0.75)
        let raw_ece = ece_two_bin(1.0, 0.25, 0.25, 3.0, 0.75, 0.75);
        let ams_p1 = ams(0.25, 2); // 1/10 = 0.10
        let ams_p2 = ams(0.75, 2); // 9/10 = 0.90
        let ams_ece = ece_two_bin(1.0, ams_p1, 0.25, 3.0, ams_p2, 0.75);

        assert!((raw_ece - 0.0).abs() < 1e-12);
        assert!((ams_p1 - 0.10).abs() < 1e-12);
        assert!((ams_p2 - 0.90).abs() < 1e-12);
        assert!((ams_ece - 0.15).abs() < 1e-12);
        assert!(ams_ece > raw_ece);
    }

    #[test]
    fn test_grim_pilot_symptom_score_impossible() {
        let n = 22.0_f64;
        let reported_mean = 11.43_f64;
        let exact_sum = reported_mean * n; // 251.46
        assert!((exact_sum - 251.46).abs() < 1e-9);
        let low_mean = 251.0 / n;
        let high_mean = 252.0 / n;
        assert!(low_mean < 11.425 && high_mean > 11.435);
    }
}

fn main() {
    let tp = 48_u64;
    let fp = 12_u64;
    let tn = 118_u64;
    let fn_ = 22_u64;
    let table_n = tp + fp + tn + fn_;
    let precision = (tp as f64) / ((tp + fp) as f64);
    let sensitivity = (tp as f64) / ((tp + fn_) as f64);

    let raw_ece = ece_two_bin(1.0, 0.25, 0.25, 3.0, 0.75, 0.75);
    let ams_ece = ece_two_bin(1.0, ams(0.25, 2), 0.25, 3.0, ams(0.75, 2), 0.75);

    println!(
        "{{\
\"synthetic\": true, \
\"triage_verdict\": \"known_subsumed\", \
\"ams_k2_at_0_25\": {:.6}, \
\"ams_k2_at_0_75\": {:.6}, \
\"ece_counterexample\": {{\"raw_ece\": {:.6}, \"ams_k2_ece\": {:.6}, \"delta\": {:.6}}}, \
\"table1_recomputation\": {{\"abstract_n\": 210, \"table_n\": {}, \"precision_actual\": {:.6}, \"precision_reported\": 0.850, \"sensitivity_actual\": {:.6}, \"sensitivity_reported\": 0.720}}\
}}",
        ams(0.25, 2),
        ams(0.75, 2),
        raw_ece,
        ams_ece,
        ams_ece - raw_ece,
        table_n,
        precision,
        sensitivity
    );
}
