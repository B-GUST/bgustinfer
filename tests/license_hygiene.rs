//! D019 — Higiene de licencias y rutas personales (solo `std`).
//!
//! Puerta de calidad de los pasos 0.3b + 0.4 del plan D019:
//!
//! * Los artefactos de doble licencia (AGPL-3.0 + B-GUST Comercial)
//!   existen y contienen los marcadores requeridos.
//! * `Cargo.toml` declara la doble licencia SPDX.
//! * Ningún archivo del crate contiene rutas personales de desarrollo
//!   (p. ej. `/home/<usuario>/...`), para mantener el repo portable
//!   (`$BGUST_MODELS_DIR` / `./models/`).

use std::fs;
use std::path::{Path, PathBuf};

/// Carpeta del crate (donde vive su `Cargo.toml`), independiente del
/// directorio de trabajo desde el que corra `cargo test`.
fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_crate_file(name: &str) -> String {
    let path = crate_root().join(name);
    fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("no se pudo leer '{name}': {e}"))
}

/// Aguja construida por fragmentos para que este propio archivo de test
/// no contenga la ruta prohibida como literal.
fn personal_path_needle() -> String {
    format!("/{}/{}", "home", "august")
}

/// Recorre el árbol del crate (sin `target/`, `.git/` ni `.cargo/`) y
/// devuelve los archivos regulares a escanear.
fn collect_repo_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if matches!(
                name.as_str(),
                "target" | ".git" | ".cargo" | ".aiyoucli" | ".GCC" | "models" | "node_modules"
            ) {
                continue;
            }
            collect_repo_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// Búsqueda de subslice en bytes (equivale a un `windows(...).any(...)`
/// sin copiar el haystack: soporta archivos binarios sin error de UTF-8).
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|window| window == needle)
}

#[test]
fn license_declara_doble_licencia_y_agpl3_completa() {
    let license = read_crate_file("LICENSE");

    assert!(
        license.contains("GNU AFFERO GENERAL PUBLIC LICENSE"),
        "LICENSE debe contener el encabezado de la AGPL-3.0"
    );
    assert!(license.contains("Version 3, 19 November 2007"));
    assert!(
        license.contains("Copyright (C) 2007 Free Software Foundation, Inc."),
        "LICENSE debe incluir el texto completo de la AGPL-3.0 (no un resumen)"
    );
    // El texto completo incluye las secciones legales de cierre.
    assert!(license.contains("TERMS AND CONDITIONS"));
    assert!(license.contains("END OF TERMS AND CONDITIONS"));

    // Encabezado dual B-GUST.
    assert!(license.contains("B-GUST"));
    assert!(license.contains("Benito August"));
    assert!(license.contains("COMMERCIAL_LICENSE.md"));
}

#[test]
fn licencia_comercial_declara_contactos_bgust() {
    let commercial = read_crate_file("COMMERCIAL_LICENSE.md");
    assert!(commercial.contains("Benito August"));
    assert!(commercial.contains("B-GUST Ecosystem"));
    assert!(commercial.contains("https://bgustops.com"));
    assert!(commercial.contains("services@bgustops.com"));
    assert!(
        commercial.to_lowercase().contains("jurisdic"),
        "la licencia comercial debe ser neutral en jurisdicción"
    );
}

#[test]
fn notice_acredita_componentes_requeridos() {
    let notice = read_crate_file("NOTICE");
    assert!(notice.contains("Benito August"));
    for component in ["bgustssm", "Axum", "Tokio", "llama.cpp", "MinIO"] {
        assert!(
            notice.contains(component),
            "NOTICE debe acreditar a '{component}'"
        );
    }
}

#[test]
fn cargo_manifest_declara_doble_licencia_spdx() {
    let manifest = read_crate_file("Cargo.toml");
    assert!(
        manifest.contains("license = \"AGPL-3.0-only OR LicenseRef-BGUST-Commercial\""),
        "Cargo.toml debe declarar la doble licencia SPDX D019"
    );
}

#[test]
fn sin_rutas_personales_en_los_archivos_del_repo() {
    let needle = personal_path_needle().into_bytes();
    let mut files = Vec::new();
    collect_repo_files(&crate_root(), &mut files);
    assert!(!files.is_empty(), "el escaneo de higiene no encontró archivos");

    let mut offenders: Vec<String> = Vec::new();
    for path in &files {
        if let Ok(bytes) = fs::read(path) {
            if contains_subslice(&bytes, &needle) {
                offenders.push(path.display().to_string());
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "archivos con rutas personales de desarrollo: {offenders:?}"
    );
}
