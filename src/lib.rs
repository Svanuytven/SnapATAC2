mod annotation;
mod call_peaks;
mod chromvar;
mod embedding;
mod export;
mod knn;
mod marker;
mod motif;
mod network;
mod preprocessing;
mod utils;
mod coaccessibility;

use pyanndata;
use pyo3::{prelude::*, PyResult};

#[cfg(not(target_env = "msvc"))]
use tikv_jemallocator::Jemalloc;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: Jemalloc = Jemalloc;

#[pymodule]
fn _snapatac2(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pyo3_log::init();

    // AnnData related functions
    m.add_class::<pyanndata::AnnData>().unwrap();
    m.add_class::<pyanndata::AnnDataSet>().unwrap();
    m.add_class::<pyanndata::PyArrayElem>().unwrap();
    m.add_function(wrap_pyfunction!(pyanndata::read, m)?)?;
    m.add_function(wrap_pyfunction!(pyanndata::read_mtx, m)?)?;
    //m.add_function(wrap_pyfunction!(pyanndata::read_csv, m)?)?;
    m.add_function(wrap_pyfunction!(pyanndata::read_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(pyanndata::concat, m)?)?;
    m.add_function(wrap_pyfunction!(pyanndata::py_get_default_write_config, m)?)?;
    m.add_function(wrap_pyfunction!(pyanndata::py_set_default_write_config, m)?)?;

    // Motif analysis related functions
    m.add_class::<motif::PyDNAMotif>().unwrap();
    m.add_class::<motif::PyDNAMotifScanner>().unwrap();
    m.add_class::<motif::PyDNAMotifTest>().unwrap();
    m.add_function(wrap_pyfunction!(motif::read_motifs, m)?)?;
    m.add_function(wrap_pyfunction!(motif::match_motifs, m)?)?;
    m.add_function(wrap_pyfunction!(motif::_match_score_matrices, m)?)?;
    m.add_function(wrap_pyfunction!(motif::overlap_regions, m)?)?;

    // Preprocessing related functions
    m.add_function(wrap_pyfunction!(preprocessing::make_fragment_file, m)?)?;
    m.add_function(wrap_pyfunction!(preprocessing::import_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(preprocessing::import_contacts, m)?)?;
    m.add_function(wrap_pyfunction!(preprocessing::import_values, m)?)?;
    m.add_function(wrap_pyfunction!(preprocessing::mk_tile_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(preprocessing::mk_gene_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(preprocessing::mk_peak_matrix, m)?)?;

    m.add_function(wrap_pyfunction!(preprocessing::tss_enrichment, m)?)?;
    m.add_function(wrap_pyfunction!(preprocessing::add_frip, m)?)?;
    m.add_function(wrap_pyfunction!(
        preprocessing::fragment_size_distribution,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(preprocessing::summary_by_chrom, m)?)?;

    m.add_function(wrap_pyfunction!(export::export_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(export::export_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(export::get_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(export::read_coverage_region, m)?)?;
    m.add_function(wrap_pyfunction!(export::read_coverage_totals, m)?)?;
    m.add_function(wrap_pyfunction!(export::get_window_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(export::read_coverage_window, m)?)?;

    m.add_function(wrap_pyfunction!(call_peaks::export_tags, m)?)?;
    m.add_function(wrap_pyfunction!(call_peaks::create_fwtrack_obj, m)?)?;
    m.add_function(wrap_pyfunction!(call_peaks::fetch_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(call_peaks::py_merge_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(call_peaks::nonoverlapping_peak_indices, m)?)?;
    m.add_function(wrap_pyfunction!(annotation::read_gene_annotation, m)?)?;
    m.add_function(wrap_pyfunction!(call_peaks::find_reproducible_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(call_peaks::call_peaks_bulk, m)?)?;

    m.add_function(wrap_pyfunction!(knn::nearest_neighbour_graph, m)?)?;
    m.add_function(wrap_pyfunction!(
        knn::approximate_nearest_neighbour_graph,
        m
    )?)?;

    m.add_function(wrap_pyfunction!(network::link_region_to_gene, m)?)?;
    m.add_function(wrap_pyfunction!(marker::marker_test, m)?)?;
    m.add_function(wrap_pyfunction!(chromvar::chromvar_bins, m)?)?;
    m.add_function(wrap_pyfunction!(chromvar::chromvar_background, m)?)?;
    m.add_function(wrap_pyfunction!(chromvar::archr_background, m)?)?;
    m.add_class::<chromvar::ChromVarKernel>()?;

    m.add_function(wrap_pyfunction!(utils::aggregate_x, m)?)?;
    m.add_function(wrap_pyfunction!(utils::jaccard_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(utils::cosine_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(utils::pearson, m)?)?;
    m.add_function(wrap_pyfunction!(utils::spearman, m)?)?;
    m.add_function(wrap_pyfunction!(utils::simple_lin_reg, m)?)?;
    m.add_function(wrap_pyfunction!(utils::jm_regress, m)?)?;
    m.add_function(wrap_pyfunction!(utils::read_regions, m)?)?;
    m.add_function(wrap_pyfunction!(utils::intersect_bed, m)?)?;
    m.add_function(wrap_pyfunction!(utils::kmeans, m)?)?;
    m.add_function(wrap_pyfunction!(utils::total_size_of_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(embedding::spectral_embedding, m)?)?;
    m.add_function(wrap_pyfunction!(embedding::multi_spectral_embedding, m)?)?;
    m.add_function(wrap_pyfunction!(embedding::spectral_embedding_nystrom, m)?)?;
    m.add_function(wrap_pyfunction!(coaccessibility::coaccessibility_seed_cells, m)?)?;
    m.add_function(wrap_pyfunction!(coaccessibility::coaccessibility_nearest_cells, m)?)?;
    m.add_function(wrap_pyfunction!(coaccessibility::coaccessibility_non_overlapping, m)?)?;
    m.add_class::<coaccessibility::CoAccessibilityKernel>()?;

    Ok(())
}
