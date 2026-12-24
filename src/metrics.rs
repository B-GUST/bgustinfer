//! D019 — Telemetría Prometheus del motor `bgustinfer`.
//!
//! Módulo ligero en Rust puro (sin dependencias externas: ni `prometheus`,
//! ni `metrics`, ni `lazy_static`) que expone contadores atómicos
//! thread-safe y los renderiza en formato *Prometheus text exposition*
//! v0.0.4 para servir `GET /metrics`.
//!
//! Ordenamientos de memoria: los contadores monótonos usan
//! [`Ordering::Relaxed`] (solo requieren atomicidad, no orden global),
//! mientras que el gauge `active_requests` usa [`Ordering::SeqCst`] para
//! mantener la coherencia entre incrementos y decrementos concurrentes.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// Contadores de telemetría del motor `bgustinfer`.
///
/// Se comparte como `Arc<Metrics>` entre los handlers del servidor; todas
/// las operaciones son no-bloqueantes y seguras desde múltiples hilos.
#[derive(Debug, Default)]
pub struct Metrics {
    /// Total de solicitudes de inferencia recibidas (counter).
    pub requests_total: AtomicU64,
    /// Total de solicitudes de inferencia fallidas (counter).
    pub requests_errors_total: AtomicU64,
    /// Total de tokens generados por el motor (counter).
    pub tokens_generated_total: AtomicU64,
    /// Solicitudes de inferencia en vuelo (gauge).
    pub active_requests: AtomicU64,
    /// Suma acumulada de duración de inferencia en milisegundos (counter).
    pub inference_duration_ms_sum: AtomicU64,
}

impl Metrics {
    /// Crea un conjunto de contadores en cero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registra el inicio de una solicitud: `requests_total += 1` y
    /// `active_requests += 1`.
    pub fn record_request_start(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.active_requests.fetch_add(1, Ordering::SeqCst);
    }

    /// Registra el fin de una solicitud (éxito o error): decrementa el
    /// gauge `active_requests` sin permitir underflow.
    pub fn record_request_end(&self) {
        let _ = self.active_requests.fetch_update(
            Ordering::SeqCst,
            Ordering::SeqCst,
            |v| v.checked_sub(1),
        );
    }

    /// Registra una solicitud fallida: `requests_errors_total += 1`.
    pub fn record_request_error(&self) {
        self.requests_errors_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Suma tokens generados: `tokens_generated_total += tokens`.
    pub fn add_tokens(&self, tokens: u64) {
        self.tokens_generated_total
            .fetch_add(tokens, Ordering::Relaxed);
    }

    /// Acumula una duración de inferencia: `inference_duration_ms_sum += ms`.
    pub fn observe_inference_duration_ms(&self, duration_ms: u64) {
        self.inference_duration_ms_sum
            .fetch_add(duration_ms, Ordering::Relaxed);
    }

    /// Renderiza la exposición Prometheus v0.0.4 usando `backend` como
    /// label de todas las métricas.
    ///
    /// ```text
    /// # HELP requests_total Total de solicitudes de inferencia recibidas.
    /// # TYPE requests_total counter
    /// requests_total{backend="llama-http"} 3
    /// ```
    ///
    /// El `backend_label` se sanitiza (se escapan `"` y `\`, y se colapsan
    /// los saltos de línea) para no romper el formato de exposición.
    pub fn render_prometheus(&self, backend_label: &str) -> String {
        let label = sanitize_label_value(backend_label);
        let mut out = String::new();

        let _ = writeln!(
            out,
            "# HELP requests_total Total de solicitudes de inferencia recibidas."
        );
        let _ = writeln!(out, "# TYPE requests_total counter");
        let _ = writeln!(
            out,
            "requests_total{{backend=\"{label}\"}} {}",
            self.requests_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP requests_errors_total Solicitudes de inferencia fallidas."
        );
        let _ = writeln!(out, "# TYPE requests_errors_total counter");
        let _ = writeln!(
            out,
            "requests_errors_total{{backend=\"{label}\"}} {}",
            self.requests_errors_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP tokens_generated_total Tokens generados por el motor."
        );
        let _ = writeln!(out, "# TYPE tokens_generated_total counter");
        let _ = writeln!(
            out,
            "tokens_generated_total{{backend=\"{label}\"}} {}",
            self.tokens_generated_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP active_requests Solicitudes de inferencia en vuelo."
        );
        let _ = writeln!(out, "# TYPE active_requests gauge");
        let _ = writeln!(
            out,
            "active_requests{{backend=\"{label}\"}} {}",
            self.active_requests.load(Ordering::SeqCst)
        );

        let _ = writeln!(
            out,
            "# HELP inference_duration_ms_sum Suma de duración de inferencia (ms)."
        );
        let _ = writeln!(out, "# TYPE inference_duration_ms_sum counter");
        let _ = writeln!(
            out,
            "inference_duration_ms_sum{{backend=\"{label}\"}} {}",
            self.inference_duration_ms_sum.load(Ordering::Relaxed)
        );

        out
    }
}

/// Sanitiza un valor para usarlo como label Prometheus: escapa `\` y `"`,
/// y colapsa saltos de línea a espacios (un `\n` dentro del label rompería
/// el formato de exposición línea a línea).
fn sanitize_label_value(label: &str) -> String {
    label
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
        .replace('\r', " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const LABEL: &str = "llama-http";

    #[test]
    fn render_contiene_help_y_type_de_cada_metrica() {
        let out = Metrics::new().render_prometheus(LABEL);

        assert!(out.contains("# HELP requests_total "));
        assert!(out.contains("# TYPE requests_total counter"));

        assert!(out.contains("# HELP requests_errors_total "));
        assert!(out.contains("# TYPE requests_errors_total counter"));

        assert!(out.contains("# HELP tokens_generated_total "));
        assert!(out.contains("# TYPE tokens_generated_total counter"));

        assert!(out.contains("# HELP active_requests "));
        assert!(out.contains("# TYPE active_requests gauge"));

        assert!(out.contains("# HELP inference_duration_ms_sum "));
        assert!(out.contains("# TYPE inference_duration_ms_sum counter"));
    }

    #[test]
    fn render_muestra_valores_en_cero_al_inicio() {
        let out = Metrics::new().render_prometheus(LABEL);
        for metric in [
            "requests_total",
            "requests_errors_total",
            "tokens_generated_total",
            "active_requests",
            "inference_duration_ms_sum",
        ] {
            assert!(
                out.contains(&format!("{metric}{{backend=\"{LABEL}\"}} 0")),
                "la métrica {metric} no renderiza 0 en el arranque:\n{out}"
            );
        }
    }

    #[test]
    fn contadores_reflejan_incrementos() {
        let metrics = Metrics::new();
        metrics.record_request_start();
        metrics.record_request_start();
        metrics.record_request_error();
        metrics.add_tokens(7);
        metrics.add_tokens(5);
        metrics.observe_inference_duration_ms(120);

        let out = metrics.render_prometheus(LABEL);
        assert!(out.contains("requests_total{backend=\"llama-http\"} 2"));
        assert!(out.contains("requests_errors_total{backend=\"llama-http\"} 1"));
        assert!(out.contains("tokens_generated_total{backend=\"llama-http\"} 12"));
        assert!(
            out.contains("inference_duration_ms_sum{backend=\"llama-http\"} 120")
        );
        // Dos `start` sin `end`: el gauge queda en 2.
        assert!(out.contains("active_requests{backend=\"llama-http\"} 2"));
    }

    #[test]
    fn gauge_active_requests_decrementa_y_no_hace_underflow() {
        let metrics = Metrics::new();
        metrics.record_request_start();
        metrics.record_request_end();
        // Un `end` sin `start` previo debe dejar el gauge clamped en 0,
        // nunca en u64::MAX por underflow.
        metrics.record_request_end();
        assert_eq!(metrics.active_requests.load(Ordering::SeqCst), 0);

        let out = metrics.render_prometheus(LABEL);
        assert!(out.contains("active_requests{backend=\"llama-http\"} 0"));
    }

    #[test]
    fn label_hostil_se_sanitiza_sin_romper_el_formato() {
        let hostile = format!("a{}b{}c{}d", '"', '\\', '\n');
        let metrics = Metrics::new();

        assert_eq!(sanitize_label_value(&hostile), "a\\\"b\\\\c d");
        assert_eq!(sanitize_label_value(LABEL), LABEL);

        let out = metrics.render_prometheus(&hostile);
        // El label escapado aparece en las líneas de muestra y ningún
        // salto de línea del label puede partir la exposición.
        assert!(out.contains("requests_total{backend=\"a\\\"b\\\\c d\"} 0"));
        assert!(!out.contains("backend=\"a\n"));
        // La exposición termina en salto de línea (requisito v0.0.4).
        assert!(out.ends_with('\n'));
    }

    #[test]
    fn lineas_de_muestra_bien_formadas() {
        let metrics = Metrics::new();
        metrics.record_request_start();
        metrics.add_tokens(3);

        let out = metrics.render_prometheus(LABEL);
        let samples: Vec<&str> = out
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        assert_eq!(samples.len(), 5, "deben ser 5 líneas de muestra:\n{out}");

        for line in samples {
            assert!(line.contains("{backend=\""), "línea sin label: {line}");
            let value = line.rsplit(' ').next().unwrap_or_default();
            assert!(
                value.chars().all(|c| c.is_ascii_digit()),
                "valor no numérico en: {line}"
            );
        }
    }

    #[test]
    fn contadores_son_thread_safe() {
        use std::sync::Arc;

        let metrics = Arc::new(Metrics::new());
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let m = Arc::clone(&metrics);
                std::thread::spawn(move || {
                    for _ in 0..250 {
                        m.record_request_start();
                        m.add_tokens(2);
                        m.record_request_end();
                    }
                })
            })
            .collect();

        for handle in handles {
            handle.join().expect("el hilo de telemetría no debe fallar");
        }

        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 1000);
        assert_eq!(
            metrics.tokens_generated_total.load(Ordering::Relaxed),
            2000
        );
        assert_eq!(metrics.active_requests.load(Ordering::SeqCst), 0);
    }
}
