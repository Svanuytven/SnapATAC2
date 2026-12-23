use anyhow::{Context, Result};
use noodles::{core::Position, gff, gtf};
use polars::prelude::{Column, DataFrame};
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use snapatac2_core::utils;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::PathBuf;

/// One gene, pooled from the transcripts that belong to it.
struct Gene {
    chrom: String,
    left: u64,
    right: u64,
    strand: char,
    name: String,
}

#[derive(Default)]
struct Annotation {
    genes: HashMap<(String, String), Gene>,
    exon_chroms: Vec<String>,
    exon_starts: Vec<u64>,
    exon_ends: Vec<u64>,
    exon_names: Vec<Option<String>>,
    tss_chroms: Vec<String>,
    tss_positions: Vec<u64>,
    tss_names: Vec<String>,
}

impl Annotation {
    /// Fold one record in, if it is one of the three features that matter.
    fn add<R: gff::feature::Record>(
        &mut self,
        record: &R,
        gene_name_key: &str,
        gene_id_key: &str,
    ) -> Result<()> {
        let ty = record.ty().to_string();
        // GENCODE and GTF call a transcript "transcript"; Ensembl's GFF3 calls
        // a protein-coding one "mRNA". Anything else is skipped.
        if ty != "transcript" && ty != "mRNA" && ty != "exon" {
            return Ok(());
        }
        // GFF and GTF are both 1-based and inclusive; everything here is the
        // half-open 0-based interval the peak tables use.
        let left = <Position as TryInto<usize>>::try_into(record.feature_start()?)? as u64 - 1;
        let right = <Position as TryInto<usize>>::try_into(record.feature_end()?)? as u64;
        let chrom = record.reference_sequence_name().to_string();

        let attributes = record.attributes();
        let attr = |key: &str| -> Option<String> {
            attributes
                .get(key.as_bytes())
                .and_then(|v| v.ok())
                .and_then(|v| v.as_string().map(|x| x.to_string()))
        };

        if ty == "exon" {
            self.exon_chroms.push(chrom);
            self.exon_starts.push(left);
            self.exon_ends.push(right);
            // The gene's name, so a browser track can draw each gene's exons on
            // that gene's row, as ArchR does by matching exons on their symbol.
            self.exon_names
                .push(attr(gene_name_key).or_else(|| attr(gene_id_key)));
            return Ok(());
        }
        let id = attr(gene_id_key)
            .or_else(|| attr(gene_name_key))
            .with_context(|| format!("a transcript carries neither {gene_id_key} nor {gene_name_key}"))?;
        let name = attr(gene_name_key).unwrap_or_else(|| id.clone());
        let strand = match record.strand()? {
            noodles::gff::feature::record::Strand::Reverse => '-',
            _ => '+',
        };

        // A transcript starts at its left end on the forward strand and its
        // right end on the reverse one, which is the TSS ArchR measures to.
        self.tss_chroms.push(chrom.clone());
        self.tss_positions
            .push(if strand == '-' { right - 1 } else { left });
        self.tss_names.push(name.clone());

        self.genes
            .entry((chrom.clone(), id))
            .and_modify(|g| {
                g.left = g.left.min(left);
                g.right = g.right.max(right);
            })
            .or_insert(Gene {
                chrom,
                left,
                right,
                strand,
                name,
            });
        Ok(())
    }

    fn into_frames(self) -> Result<(DataFrame, DataFrame, DataFrame)> {
        let mut names = Vec::with_capacity(self.genes.len());
        let mut ids = Vec::with_capacity(self.genes.len());
        let mut chroms = Vec::with_capacity(self.genes.len());
        let mut starts = Vec::with_capacity(self.genes.len());
        let mut ends = Vec::with_capacity(self.genes.len());
        let mut strands = Vec::with_capacity(self.genes.len());
        // A HashMap iterates in a different order on every run: sort, so the
        // same file always gives the same table, and the first of two genes
        // that share an id (the PAR genes on chrX and chrY) is always the same.
        let mut genes: Vec<_> = self.genes.into_iter().collect();
        genes.sort_unstable_by(|((_, a_id), a), ((_, b_id), b)| {
            (&a.chrom, a.left, a.right, a_id).cmp(&(&b.chrom, b.left, b.right, b_id))
        });
        for ((_, id), gene) in genes {
            ids.push(id);
            names.push(gene.name);
            chroms.push(gene.chrom);
            starts.push(gene.left);
            ends.push(gene.right);
            strands.push(gene.strand.to_string());
        }
        let genes = DataFrame::new_infer_height(vec![
            Column::new("chrom".into(), chroms),
            Column::new("start".into(), starts),
            Column::new("end".into(), ends),
            Column::new("strand".into(), strands),
            Column::new("gene_name".into(), names),
            Column::new("gene_id".into(), ids),
        ])?;
        let exons = DataFrame::new_infer_height(vec![
            Column::new("chrom".into(), self.exon_chroms),
            Column::new("start".into(), self.exon_starts),
            Column::new("end".into(), self.exon_ends),
            Column::new("gene_name".into(), self.exon_names),
        ])?;
        let tss = DataFrame::new_infer_height(vec![
            Column::new("chrom".into(), self.tss_chroms),
            Column::new("position".into(), self.tss_positions),
            Column::new("name".into(), self.tss_names),
        ])?;
        Ok((genes, exons, tss))
    }
}

fn read_gtf<R: BufRead>(input: R, name_key: &str, id_key: &str) -> Result<Annotation> {
    let mut out = Annotation::default();
    let mut reader = gtf::io::Reader::new(input);
    for record in reader.record_bufs() {
        out.add(
            &record.with_context(|| "failed to read a GTF record")?,
            name_key,
            id_key,
        )?;
    }
    Ok(out)
}

fn read_gff<R: BufRead>(input: R, name_key: &str, id_key: &str) -> Result<Annotation> {
    let mut out = Annotation::default();
    let mut reader = gff::io::Reader::new(input);
    for record in reader.record_bufs() {
        out.add(
            &record.with_context(|| "failed to read a GFF record")?,
            name_key,
            id_key,
        )?;
    }
    Ok(out)
}

/// Read genes, exons and transcript start sites from a GTF or GFF file.
///
/// ArchR keeps these as three separate GRanges in `geneAnnotation`, and
/// `.fastAnnoPeaks` (`R/ReproduciblePeakSet.R`, line 604) needs all three: gene
/// bodies and their start positions for the nearest gene and the promoter
/// window, exons to tell an exonic peak from an intronic one, and the
/// per-transcript TSS for the distance to the nearest one.
///
/// Returns three tables: genes as `chrom, start, end, strand, gene_name,
/// gene_id`, one row per gene id and chromosome pooled over its transcripts,
/// sorted by chromosome name, start, end and id; exons as `chrom,
/// start, end, gene_name`, the name falling back to the gene id as it does for
/// genes; and TSS as `chrom, position, name`, one row per transcript.
/// Coordinates are 0-based and half-open, as everywhere else in this package.
#[pyfunction]
#[pyo3(signature = (filename, gene_name_key="gene_name", gene_id_key="gene_id"))]
pub(crate) fn read_gene_annotation(
    filename: PathBuf,
    gene_name_key: &str,
    gene_id_key: &str,
) -> Result<(PyDataFrame, PyDataFrame, PyDataFrame)> {
    let unzipped = if filename.extension().map_or(false, |x| x == "gz") {
        PathBuf::from(filename.file_stem().unwrap())
    } else {
        filename.clone()
    };
    anyhow::ensure!(
        filename.exists(),
        "no such annotation file: {}",
        filename.display()
    );
    let open = || std::io::BufReader::new(utils::open_file_for_read(&filename));
    let annotation = match unzipped.extension().and_then(|x| x.to_str()) {
        Some("gff") | Some("gff3") => read_gff(open(), gene_name_key, gene_id_key)?,
        Some("gtf") => read_gtf(open(), gene_name_key, gene_id_key)?,
        // No usable extension, so try one and fall back to the other.
        _ => match read_gff(open(), gene_name_key, gene_id_key) {
            Ok(x) if !x.genes.is_empty() => x,
            _ => read_gtf(open(), gene_name_key, gene_id_key)?,
        },
    };
    let (genes, exons, tss) = annotation.into_frames()?;
    anyhow::ensure!(
        genes.height() > 0,
        "no transcripts found in {}; is it a GTF or GFF annotation?",
        filename.display(),
    );
    Ok((PyDataFrame(genes), PyDataFrame(exons), PyDataFrame(tss)))
}
