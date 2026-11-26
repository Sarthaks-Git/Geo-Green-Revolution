"""
GeoGreen Revolution — Utilities Module
========================================
Visualization, map generation, and report saving functions.

UPGRADED: Added ML land-cover map, NDWI map, comparison map,
fused classification map, and enhanced summary report with
model metadata and academic documentation.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

from config import (
    RULEBASED_LAND_CLASS_LABELS, RULEBASED_LAND_CLASS_COLORS,
    ML_LAND_CLASS_LABELS, ML_LAND_CLASS_COLORS,
    OUTPUT_DIR, OUTPUT_DPI, FIGURE_SIZE,
    LAND_CLASS_LABELS, LAND_CLASS_COLORS,
    MODEL_INFO, REGION_NAME,
)


def ensure_output_dir():
    """Create the output directory if it does not exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


# ──────────────────────────────────────────────────────────────
# NDVI MAP
# ──────────────────────────────────────────────────────────────
def save_ndvi_map(ndvi, output_path=None):
    """
    Generate and save a color-coded NDVI map.
    Red = low NDVI (barren), Green = high NDVI (vegetated).
    """
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "ndvi_map.png")

    fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)

    im = ax.imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7, label="NDVI Value")
    cbar.ax.tick_params(labelsize=10)

    ax.set_title("NDVI Map — Vegetation Health Index", fontsize=16, fontweight="bold")
    ax.set_xlabel("Column (pixels)", fontsize=11)
    ax.set_ylabel("Row (pixels)", fontsize=11)

    for val, label in [(0.0, "Water"), (0.12, "Built-up"), (0.25, "Sparse"), (0.45, "Dense")]:
        cbar.ax.axhline(y=val, color="black", linewidth=0.8, linestyle="--")

    plt.tight_layout()
    fig.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] NDVI map saved: {output_path}")


# ──────────────────────────────────────────────────────────────
# NDWI MAP (NEW)
# ──────────────────────────────────────────────────────────────
def save_ndwi_map(ndwi, output_path=None):
    """
    Generate and save a color-coded NDWI (water index) map.
    Blue = high NDWI (water), Brown = low NDWI (dry land).
    """
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "ndwi_map.png")

    fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)

    im = ax.imshow(ndwi, cmap="RdYlBu", vmin=-0.5, vmax=0.5)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7, label="NDWI Value")
    cbar.ax.tick_params(labelsize=10)

    # Mark water threshold
    cbar.ax.axhline(y=0.3, color="red", linewidth=1.5, linestyle="--")

    ax.set_title("NDWI Map — Water Detection Index", fontsize=16, fontweight="bold")
    ax.set_xlabel("Column (pixels)", fontsize=11)
    ax.set_ylabel("Row (pixels)", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] NDWI map saved: {output_path}")


# ──────────────────────────────────────────────────────────────
# RULE-BASED CLASSIFICATION MAP
# ──────────────────────────────────────────────────────────────
def save_classification_map(classification, output_path=None):
    """
    Generate and save a RULE-BASED classification map (NDVI thresholds).
    """
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "classification_map_rulebased.png")

    colors = [RULEBASED_LAND_CLASS_COLORS[i] for i in sorted(RULEBASED_LAND_CLASS_COLORS.keys())]
    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)
    im = ax.imshow(classification, cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest")

    patches = [
        mpatches.Patch(color=RULEBASED_LAND_CLASS_COLORS[k],
                       label=RULEBASED_LAND_CLASS_LABELS[k])
        for k in sorted(RULEBASED_LAND_CLASS_LABELS.keys())
    ]
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=10, framealpha=0.9,
              title="Land Classes (Rule-Based)", title_fontsize=11)

    ax.set_title("Land Classification — Rule-Based (NDVI Thresholds)",
                 fontsize=16, fontweight="bold")
    ax.set_xlabel("Column (pixels)", fontsize=11)
    ax.set_ylabel("Row (pixels)", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] Rule-based classification map saved: {output_path}")


# ──────────────────────────────────────────────────────────────
# ML LAND-COVER MAP (NEW)
# ──────────────────────────────────────────────────────────────
def save_ml_landcover_map(ml_classification, output_path=None):
    """
    Generate and save the ML-based (ESA WorldCover) land-cover map.
    This is the PRIMARY classification output of the upgraded system.
    """
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "ml_landcover_map.png")

    # Build custom colormap for 8 classes (0–7)
    colors = [ML_LAND_CLASS_COLORS[i] for i in range(8)]
    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)
    im = ax.imshow(ml_classification, cmap=cmap, vmin=-0.5, vmax=7.5,
                   interpolation="nearest")

    # Create legend (skip class 0 if no pixels)
    patches = []
    for k in sorted(ML_LAND_CLASS_LABELS.keys()):
        if k == 0 and np.count_nonzero(ml_classification == 0) == 0:
            continue
        patches.append(
            mpatches.Patch(color=ML_LAND_CLASS_COLORS[k],
                           label=ML_LAND_CLASS_LABELS[k])
        )
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9, framealpha=0.9,
              title="Land Cover (ML — ESA WorldCover)", title_fontsize=10)

    ax.set_title(
        "AI Land-Cover Classification — ESA WorldCover (Pretrained DL Model)",
        fontsize=15, fontweight="bold"
    )
    ax.set_xlabel("Column (pixels)", fontsize=11)
    ax.set_ylabel("Row (pixels)", fontsize=11)

    # Add model info as text
    info_text = (
        f"Model: {MODEL_INFO['name']}\n"
        f"Algorithm: {MODEL_INFO['algorithm']}\n"
        f"Accuracy: {MODEL_INFO['overall_accuracy']}"
    )
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=8,
            verticalalignment='bottom', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    fig.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] ML land-cover map saved: {output_path}")


# ──────────────────────────────────────────────────────────────
# FUSED CLASSIFICATION MAP (NEW)
# ──────────────────────────────────────────────────────────────
def save_fused_map(fused_classification, ml_classification=None, output_path=None):
    """
    Generate and save the FUSED land-cover map showing NDVI/NDWI refinements.
    Shows a side-by-side: left = ML raw, right = Fused, with a difference overlay.
    """
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "fused_landcover_map.png")

    colors = [ML_LAND_CLASS_COLORS[i] for i in range(8)]
    cmap = ListedColormap(colors)

    if ml_classification is not None:
        # Side-by-side comparison figure
        fig, axes = plt.subplots(1, 3, figsize=(22, 7))

        # Left: Raw ML
        axes[0].imshow(ml_classification, cmap=cmap, vmin=-0.5, vmax=7.5,
                       interpolation="nearest")
        axes[0].set_title("ML Classification\n(ESA WorldCover — raw)",
                          fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Column (pixels)")
        axes[0].set_ylabel("Row (pixels)")

        # Middle: Fused
        axes[1].imshow(fused_classification, cmap=cmap, vmin=-0.5, vmax=7.5,
                       interpolation="nearest")
        patches = []
        for k in sorted(ML_LAND_CLASS_LABELS.keys()):
            if np.count_nonzero(fused_classification == k) == 0:
                continue
            patches.append(mpatches.Patch(color=ML_LAND_CLASS_COLORS[k],
                                          label=ML_LAND_CLASS_LABELS[k]))
        axes[1].legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8,
                       framealpha=0.9, title="Land Cover Classes", title_fontsize=9)
        axes[1].set_title("Fused Classification\n(ML + NDVI/NDWI Refinement)",
                          fontsize=13, fontweight="bold", color="#1a6e2e")
        axes[1].set_xlabel("Column (pixels)")

        # Right: Difference (changed pixels highlighted)
        diff = (ml_classification != fused_classification).astype(np.uint8)
        n_changed = int(np.count_nonzero(diff))
        pct_changed = n_changed / diff.size * 100
        diff_cmap = ListedColormap(["#1e2836", "#ff6b35"])  # unchanged=dark, changed=orange
        axes[2].imshow(diff, cmap=diff_cmap, vmin=0, vmax=1, interpolation="nearest")
        axes[2].set_title(
            f"Index-Refined Pixels\n{n_changed:,} pixels changed ({pct_changed:.1f}%)",
            fontsize=13, fontweight="bold", color="#ff6b35"
        )
        axes[2].set_xlabel("Column (pixels)")
        diff_patches = [
            mpatches.Patch(color="#1e2836", label="Unchanged (ML = Fused)"),
            mpatches.Patch(color="#ff6b35", label="Refined by NDVI/NDWI"),
        ]
        axes[2].legend(handles=diff_patches, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9,
                       framealpha=0.9)

        fig.suptitle(
            "Fused Land-Cover Map — ESA WorldCover ML + Spectral Index Refinement",
            fontsize=15, fontweight="bold", y=1.01
        )
    else:
        # Fallback: single panel
        fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)
        ax.imshow(fused_classification, cmap=cmap, vmin=-0.5, vmax=7.5,
                  interpolation="nearest")
        patches = [
            mpatches.Patch(color=ML_LAND_CLASS_COLORS[k],
                           label=ML_LAND_CLASS_LABELS[k])
            for k in sorted(ML_LAND_CLASS_LABELS.keys())
            if np.count_nonzero(fused_classification == k) > 0
        ]
        ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9, framealpha=0.9,
                  title="Fused Land Cover (ML + Indices)", title_fontsize=10)
        ax.set_title("Fused Land-Cover Map — ML + Spectral Index Refinement",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Column (pixels)")
        ax.set_ylabel("Row (pixels)")

    plt.tight_layout()
    fig.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] Fused land-cover map saved: {output_path}")


# ──────────────────────────────────────────────────────────────
# RECOMMENDATION MAP
# ──────────────────────────────────────────────────────────────
def save_recommendation_map(classification, zone_df, grid_size=50, output_path=None):
    """
    Generate a recommendation overlay map showing intervention zones.
    """
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "recommendation_map.png")

    h, w = classification.shape
    priority_map = np.full((h, w), fill_value=0, dtype=np.int8)

    priority_values = {"None": 0, "Low": 1, "Medium": 2, "High": 3}

    for _, row in zone_df.iterrows():
        r = int(row["row_start"])
        c = int(row["col_start"])
        r_end = min(r + grid_size, h)
        c_end = min(c + grid_size, w)
        pri = priority_values.get(row.get("priority", "None"), 0)
        priority_map[r:r_end, c:c_end] = pri

    colors_pri = [
        (0.9, 0.9, 0.9, 0.3),    # None — very light grey
        (0.56, 0.78, 0.34, 0.7),  # Low — green
        (1.0, 0.85, 0.0, 0.8),    # Medium — amber
        (0.9, 0.2, 0.2, 0.9),     # High — red
    ]
    cmap_pri = ListedColormap(colors_pri)

    fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)
    ax.imshow(classification, cmap="Greys_r", alpha=0.3)
    im = ax.imshow(priority_map, cmap=cmap_pri, vmin=-0.5, vmax=3.5,
                   alpha=0.7, interpolation="nearest")

    patches = [
        mpatches.Patch(color=colors_pri[0], label="No Intervention"),
        mpatches.Patch(color=colors_pri[1], label="Low Priority"),
        mpatches.Patch(color=colors_pri[2], label="Medium Priority"),
        mpatches.Patch(color=colors_pri[3], label="High Priority — Immediate Action"),
    ]
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=10, framealpha=0.9,
              title="Greening Intervention Priority", title_fontsize=11)

    ax.set_title("Recommended Greening Interventions — Priority Map",
                 fontsize=16, fontweight="bold")
    ax.set_xlabel("Column (pixels)", fontsize=11)
    ax.set_ylabel("Row (pixels)", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] Recommendation map saved: {output_path}")


# ──────────────────────────────────────────────────────────────
# RGB COMPOSITE
# ──────────────────────────────────────────────────────────────
def save_rgb_composite(rgb_image, output_path=None):
    """Save the RGB composite image for visual reference."""
    if rgb_image is None:
        return

    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "rgb_composite.png")

    fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)
    ax.imshow(rgb_image)
    ax.set_title(f"True Color Composite (RGB) — {REGION_NAME}",
                 fontsize=16, fontweight="bold")
    ax.set_xlabel("Column (pixels)", fontsize=11)
    ax.set_ylabel("Row (pixels)", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] RGB composite saved: {output_path}")


# ──────────────────────────────────────────────────────────────
# REPORTS
# ──────────────────────────────────────────────────────────────
def save_report(zone_df, output_path=None):
    """Save the full recommendation report as CSV."""
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "recommendations.csv")

    zone_df.to_csv(output_path, index=False)
    print(f"  [SAVE] Report saved: {output_path}")


def compute_raster_geometry(profile, shape):
    """
    Work out pixel size (metres), WGS84 bounds and total area from a rasterio profile.

    Projected CRSs (e.g. UTM) are assumed to be in metres. Geographic CRSs
    (EPSG:4326) are converted with a local degrees->metres approximation.
    Returns a dict; values are None if the profile has no georeferencing.
    """
    import math

    h, w = int(shape[0]), int(shape[1])
    geo = {"pixel_width_m": None, "pixel_height_m": None,
           "bounds_wgs84": None, "area_km2": None}
    transform = profile.get("transform") if profile else None
    crs = profile.get("crs") if profile else None
    if transform is None or crs is None:
        return geo
    try:
        from rasterio.transform import array_bounds
        from rasterio.warp import transform_bounds

        west, south, east, north = array_bounds(h, w, transform)
        if not crs.is_geographic:
            west, south, east, north = transform_bounds(crs, "EPSG:4326", west, south, east, north)
            px_w, px_h = abs(transform.a), abs(transform.e)
        else:
            mid_lat = math.radians((south + north) / 2)
            px_w = abs(transform.a) * 111_320 * math.cos(mid_lat)
            px_h = abs(transform.e) * 110_574
        geo.update({
            "pixel_width_m": round(px_w, 3),
            "pixel_height_m": round(px_h, 3),
            "bounds_wgs84": {"west": west, "south": south, "east": east, "north": north},
            "area_km2": round(h * w * px_w * px_h / 1e6, 2),
        })
    except Exception as e:  # never fail the pipeline over metadata
        print(f"  [WARN] Could not compute raster geometry: {e}")
    return geo


def save_run_metadata(profile, shape, grid_size, use_ml, satellite_path=None,
                      output_path=None):
    """
    Save run metadata (image size, georeferencing, zone grid) as JSON so the
    dashboard can show real areas and map positions instead of guessing.
    """
    import json
    import datetime

    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "run_metadata.json")

    meta = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "satellite_file": os.path.basename(satellite_path) if satellite_path else None,
        "image_height": int(shape[0]),
        "image_width": int(shape[1]),
        "grid_size": int(grid_size),
        "mode": "ml" if use_ml else "rule-based",
    }
    meta.update(compute_raster_geometry(profile, shape))

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  [SAVE] Run metadata saved: {output_path}")
    return meta


def save_summary_statistics(classification, ndvi, zone_df, output_path=None,
                            ml_classification=None, ndwi=None,
                            comparison_stats=None, use_ml=False):
    """
    Save a comprehensive human-readable summary report.

    UPGRADED: Includes ML model info, comparison stats, and
    academic documentation section.
    """
    ensure_output_dir()
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "summary_statistics.txt")

    total = classification.size
    class_labels = ML_LAND_CLASS_LABELS if use_ml else RULEBASED_LAND_CLASS_LABELS
    target_class = ml_classification if (use_ml and ml_classification is not None) else classification

    lines = [
        "=" * 65,
        "  GeoGreen Revolution — AI-Powered Analysis Report",
        "=" * 65,
        "",
        f"  Pilot Region     : {REGION_NAME}",
        f"  Image dimensions : {classification.shape[1]} x {classification.shape[0]} pixels",
        f"  Total pixels     : {total:,}",
        f"  NDVI range       : {np.nanmin(ndvi):.4f} to {np.nanmax(ndvi):.4f}",
        f"  NDVI mean        : {np.nanmean(ndvi):.4f}",
    ]

    if ndwi is not None:
        lines.append(f"  NDWI range       : {np.nanmin(ndwi):.4f} to {np.nanmax(ndwi):.4f}")
        water_pct = np.count_nonzero(ndwi > 0.3) / total * 100
        lines.append(f"  Water (NDWI>0.3) : {water_pct:.1f}%")

    # ── ML Model Information ──────────────────────────────────
    if use_ml:
        lines.extend([
            "",
            "  ─── AI / ML MODEL INFORMATION ───",
            f"  Model Name       : {MODEL_INFO['name']}",
            f"  Algorithm        : {MODEL_INFO['algorithm']}",
            f"  Resolution       : {MODEL_INFO['resolution']}",
            f"  Overall Accuracy : {MODEL_INFO['overall_accuracy']}",
            f"  Source           : {MODEL_INFO['source']}",
            f"  License          : {MODEL_INFO['license']}",
            "",
            "  CLASSIFICATION METHOD: ML (Pretrained Deep Learning Model)",
            "  The land-cover map is produced by ESA's pretrained model",
            "  trained on Sentinel-1/2 data using a U-Net + Random Forest",
            "  ensemble. We perform inference by loading this model output",
            "  and refining it with NDVI/NDWI spectral indices.",
        ])

    # ── Land Cover Distribution ───────────────────────────────
    lines.extend([
        "",
        "  ─── LAND COVER DISTRIBUTION ───",
    ])

    for class_id, label in class_labels.items():
        if class_id == 0 and not use_ml:
            count = np.count_nonzero(target_class == class_id)
        else:
            count = np.count_nonzero(target_class == class_id)
        pct = (count / total) * 100
        bar = "█" * int(pct / 2)
        if pct > 0.05:
            lines.append(f"    {label:25s}: {pct:5.1f}%  {bar}")

    # ── Recommendation Summary ────────────────────────────────
    lines.extend([
        "",
        "  ─── RECOMMENDATION SUMMARY ───",
    ])

    if "recommendation" in zone_df.columns:
        rec_counts = zone_df["recommendation"].value_counts()
        for rec, count in rec_counts.items():
            lines.append(f"    {rec}: {count} zones")

    if "priority" in zone_df.columns:
        lines.extend([
            "",
            "  ─── PRIORITY BREAKDOWN ───",
        ])
        pri_counts = zone_df["priority"].value_counts()
        for pri, count in pri_counts.items():
            lines.append(f"    {pri:10s}: {count} zones")

    # ── ML vs Rule-Based Comparison ───────────────────────────
    if comparison_stats:
        lines.extend([
            "",
            "  ─── ML vs RULE-BASED COMPARISON ───",
            f"    Vegetation agreement : {comparison_stats.get('vegetation_agreement_pct', 'N/A')}%",
            f"    Bare land agreement  : {comparison_stats.get('bare_land_agreement_pct', 'N/A')}%",
            f"    Water agreement      : {comparison_stats.get('water_agreement_pct', 'N/A')}%",
            "",
            f"    ML Advantage: {comparison_stats.get('ml_advantage', 'N/A')}",
        ])

    # ── Academic Clarity ──────────────────────────────────────
    lines.extend([
        "",
        "  ─── METHODOLOGY CLARITY (for Academic Review) ───",
        "",
        "  AI / ML COMPONENT:",
        "    • ESA WorldCover pretrained deep learning model output",
        "    • Pixel-wise land-cover classification (7 classes)",
        "    • Refined using NDVI and NDWI spectral indices",
        "",
        "  RULE-BASED COMPONENT:",
        "    • NDVI-threshold classification (fallback/comparison)",
        "    • Climate-based feasibility assessment",
        "    • Decision-tree recommendation engine",
        "",
        "  LIMITATIONS:",
        "    • WorldCover model accuracy varies by region (~75% global)",
        "    • Climate data is aggregated (not pixel-level raster)",
        "    • Zone-based analysis uses fixed grid (not administrative boundaries)",
        "",
        "  FUTURE SCOPE:",
        "    • Fine-tune with local training data for higher accuracy",
        "    • Integrate pixel-level climate rasters (WorldClim)",
        "    • Add time-series change detection",
        "    • Deploy as web-based decision support dashboard",
        "",
    ])

    lines.extend([
        "=" * 65,
        "  Report generated by GeoGreen Revolution (AI-Upgraded)",
        "  " + MODEL_INFO.get("citation", ""),
        "=" * 65,
    ])

    text = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"  [SAVE] Summary statistics saved: {output_path}")
    print()
    print(text)
