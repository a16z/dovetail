// Command failures stay one JSON object. Parsed commands now carry allocation
// diagnostics; parser failures retain the previous schema. Library APIs do not
// acquire this binary-only field.
pub fn failure(bytes: &[u8]) -> serde_json::Value {
    let mut value: serde_json::Value = serde_json::from_slice(bytes).unwrap();
    if !cfg!(target_os = "linux") {
        assert!(value.get("huge_pages").is_none());
    }
    if let Some(status) = value.as_object_mut().unwrap().remove("huge_pages") {
        assert!(status["requested"].is_boolean());
        assert!(matches!(
            status["mode"].as_str().unwrap(),
            "huge-pages"
                | "advised-none-observed"
                | "advised-no-live-observation"
                | "disabled"
                | "unsupported"
                | "not-requested"
        ));
        assert!(status
            .get("anon_huge_pages_observed_at_points_kib")
            .is_some());
        assert!(status.get("anon_huge_pages_observed_max_kib").is_none());
        assert!(status.get("anon_huge_pages_kib").is_none());
        assert!(status.get("anon_huge_pages_peak_kib").is_none());
        assert_eq!(
            status["anon_huge_pages_scope"],
            "process-up-to-2-points-not-a-peak-lower-bound"
        );
        assert!(status["anon_huge_pages_live_observed"].is_boolean());
        assert!(status["host_per_size_read"].is_string());
        assert!(status["host_mode"].is_string());
        assert!(status["bytes_advised"].is_u64());
        assert!(status["advice_failures"].is_u64());
        assert_eq!(status["counter_scope"], "cli-allocation-interiors");
        assert!(
            status["anon_huge_pages_observed_at_points_kib"].is_u64()
                || status["anon_huge_pages_observed_at_points_kib"].is_null()
        );
        assert!(status["defrag"].is_string());
        assert!(matches!(
            status["process_thp_disabled"].as_str().unwrap(),
            "no" | "yes" | "unknown-3" | "unknown"
        ));
    }
    value
}
