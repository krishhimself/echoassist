import gc
import re
import time
import base64
import io
from html import escape
from pathlib import Path
import numpy as np
import librosa
from matplotlib.figure import Figure
from datetime import datetime

# Import constants from predict.py
from predict import BASE_DIR, SR, N_MELS, HOP_LENGTH

LUNG_MIN_HZ = 100   # below this is mostly heart sound and handling noise


def rolloff_frequency(spec: np.ndarray, salient: tuple) -> float:
    """Frequency (Hz) below which 90% of a time range's energy lies, counting only lung-sound bands.

    spec: mel spectrogram in dB. salient: (t0, t1) seconds from the start of spec.
    Deliberately does not name a sound type. That is the model's job.
    """
    band_hz = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=0, fmax=SR / 2)[1:-1]
    lung    = band_hz >= LUNG_MIN_HZ
    f0 = int(salient[0] * SR / HOP_LENGTH)
    f1 = max(f0 + 1, int(salient[1] * SR / HOP_LENGTH))
    energy = np.cumsum(librosa.db_to_power(spec[lung, f0:f1]).sum(axis=1))
    return float(band_hz[lung][np.searchsorted(energy, 0.9 * energy[-1])])


def generate_report_spectrogram_image(spec: np.ndarray, salient: tuple, heatmap_timeline: list = None,
                                      window: tuple = (0.0, 5.0)) -> str:
    """Renders the spectrogram with heatmap overlay and returns it as a base64 encoded PNG string."""
    # A plain Figure, because pyplot is not safe when several web requests draw at once
    fig = Figure(figsize=(8, 2.5), dpi=150)
    ax  = fig.subplots()
    ax.imshow(np.flipud(spec), aspect="auto", origin="upper", cmap="magma",
              extent=[*window, 0, N_MELS])
    ax.set_xlabel("Time in the recording (seconds)")
    ax.set_ylabel("Mel Frequency Bin")
    ax.set_title("Mel Spectrogram with Acoustic Evidence Overlay")
    
    if heatmap_timeline:
        max_drop = max([drop for _, _, drop in heatmap_timeline] + [0.01])
        for t0, t1, drop in heatmap_timeline:
            if drop > 0:
                alpha_val = min(0.4, max(0.05, (drop / max_drop) * 0.35))
                color_val = "red" if drop > 0.5 * max_drop else "cyan"
                ax.axvspan(t0, t1, color=color_val, alpha=alpha_val)
                
    if salient:
        ax.axvline(salient[0], color="cyan", linestyle="--", linewidth=1.5)
        ax.axvline(salient[1], color="cyan", linestyle="--", linewidth=1.5, label="Peak salient segment")
        ax.legend(fontsize=8, loc="upper right")
        
    fig.tight_layout()
    
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    fig.clear()
    gc.collect(1)   # a figure refers to itself, so Python would keep dozens in memory otherwise
    buf.seek(0)
    
    return base64.b64encode(buf.read()).decode("utf-8")

def build_report_html(result: dict, audio_name: str) -> str:
    """Return the summary report for one analysis as a self-contained HTML page."""
    timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    filename = escape(Path(audio_name).name)

    # spec starts at the explained window, not at 0 s
    w0 = result["window"][0]
    rolloff_hz = rolloff_frequency(result["spec"], (result["salient"][0] - w0, result["salient"][1] - w0))
    
    # Generate spectrogram image
    img_b64 = generate_report_spectrogram_image(
        result["spec"], 
        result["salient"], 
        result.get("heatmap_timeline"),
        result["window"],
    )
    
    # Format probabilities
    probs_html = ""
    for cls_name, prob_val in sorted(result["all_probs"].items(), key=lambda x: -x[1]):
        badge_color = "#4CAF50" if prob_val >= 0.70 else ("#FFC107" if prob_val >= 0.50 else "#F44336")
        probs_html += f"""
        <tr>
            <td style="padding: 8px; border-bottom: 1px solid #ddd;"><strong>{cls_name.capitalize()}</strong></td>
            <td style="padding: 8px; border-bottom: 1px solid #ddd; text-align: right;">
                <span style="display:inline-block; width:100px; background:#eee; border-radius:4px; height:12px; margin-right:8px; text-align:left;">
                    <span style="display:block; width:{prob_val*100}%; background:{badge_color}; height:100%; border-radius:4px;"></span>
                </span>
                <span style="display:inline-block; width:52px; font-weight: bold; color: {badge_color};">{prob_val:.1%}</span>
            </td>
        </tr>
        """
        
    # Format breath cycles table
    cycles_html = ""
    if result.get("cycles"):
        for i, (t0, t1, label) in enumerate(result["cycles"]):
            cycles_html += f"""
            <tr>
                <td style="padding: 6px; border-bottom: 1px solid #eee; text-align: center;">{i+1}</td>
                <td style="padding: 6px; border-bottom: 1px solid #eee; text-align: center;">{t0:.2f}s - {t1:.2f}s</td>
                <td style="padding: 6px; border-bottom: 1px solid #eee; text-align: center; font-weight: bold;">{label.upper()}</td>
            </tr>
            """
            
    # Formulate reasoning paragraph
    salient_t0, salient_t1 = result["salient"]
    peak_drop = max([drop for _, _, drop in result.get("heatmap_timeline", [])] + [0.0])
    segment = f"<strong>{salient_t0:.1f} s to {salient_t1:.1f} s</strong>"
    if peak_drop >= 0.01:
        reasoning_text = (f"The classification relies most on {segment}. Muting that second lowered "
                          f"the model score by <strong>{peak_drop * 100:.1f} points</strong>.")
    else:
        reasoning_text = ("No single second decided this result: muting any one of them barely changed "
                          f"the model score. The most influential one was {segment}.")
    tone = result["tone"]
    reasoning_text += (f" The longest steady tone in this segment lasts <strong>{tone['seconds']:.2f} s</strong> "
                       f"({tone['pitch']}). Without a wheeze it is usually under {tone['usual_without_wheeze']:.2f} s.")
    reasoning_text += (f" Within the lung-sound range ({LUNG_MIN_HZ} to {SR // 2} Hz), 90% of that second's "
                       f"energy is below about <strong>{round(rolloff_hz, -1):.0f} Hz</strong>.")

    # Quality status HTML
    quality_color = "#4CAF50" if result["quality"] == "good" else "#FFC107"
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>EchoAssist Summary Report - {filename}</title>
    <style>
        body {{
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
            color: #333;
            line-height: 1.5;
            padding: 40px;
            max-width: 800px;
            margin: 0 auto;
            background-color: #f9f9f9;
        }}
        .report-card {{
            background: #fff;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.05);
            border: 1px solid #e0e0e0;
        }}
        .header {{
            border-bottom: 2px solid #243B53;
            padding-bottom: 15px;
            margin-bottom: 25px;
        }}
        .header-title {{
            font-size: 24px;
            font-weight: bold;
            color: #243B53;
            margin: 0;
        }}
        .meta-table {{
            width: 100%;
            margin-bottom: 20px;
            font-size: 14px;
        }}
        .section-title {{
            font-size: 16px;
            font-weight: bold;
            color: #243B53;
            border-left: 4px solid #243B53;
            padding-left: 10px;
            margin-top: 30px;
            margin-bottom: 15px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .result-badge {{
            display: inline-block;
            padding: 8px 16px;
            background-color: #243B53;
            color: #fff;
            font-weight: bold;
            border-radius: 6px;
            font-size: 18px;
            text-transform: uppercase;
        }}
        .disclaimer-footer {{
            margin-top: 40px;
            border-top: 1px solid #ddd;
            padding-top: 15px;
            font-size: 11px;
            color: #777;
            text-align: center;
            line-height: 1.4;
        }}
    </style>
</head>
<body>

<div class="report-card">
    <div class="header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div class="header-title">EchoAssist Summary Report</div>
            <div style="font-size: 12px; color: #666;">Generated: {timestamp_str}</div>
        </div>
    </div>
    
    <table class="meta-table">
        <tr>
            <td style="width: 50%;"><strong>Source File:</strong> {filename}</td>
            <td style="width: 50%; text-align: right;"><strong>Model:</strong> ResNet18 + sound measurements, 4 classes</td>
        </tr>
    </table>
    
    <div class="section-title">Acoustic Classification Results</div>
    <div style="display: flex; justify-content: space-between; align-items: center; background: #f5f7fa; padding: 15px; border-radius: 8px; margin-bottom: 20px;">
        <div>
            <div style="font-size: 12px; color: #666; margin-bottom: 4px;">Primary Acoustic Feature</div>
            <div class="result-badge">{result['label']}</div>
        </div>
        <div style="text-align: right;">
            <div style="font-size: 12px; color: #666; margin-bottom: 4px;">Model Score</div>
            <div style="font-size: 24px; font-weight: bold; color: #243B53;">{result['confidence']:.1%}</div>
        </div>
    </div>
    
    <div style="display: flex; gap: 20px; margin-bottom: 25px;">
        <div style="flex: 1;">
            <table style="width: 100%; border-collapse: collapse; font-size: 14px;">
                <thead>
                    <tr style="background: #f5f7fa;">
                        <th style="padding: 8px; text-align: left; border-bottom: 2px solid #ddd;">Acoustic Class</th>
                        <th style="padding: 8px; text-align: right; border-bottom: 2px solid #ddd;">Score</th>
                    </tr>
                </thead>
                <tbody>
                    {probs_html}
                </tbody>
            </table>
        </div>
        <div style="flex: 1; border: 1px solid #eee; border-radius: 8px; padding: 15px; background: #fafafa;">
            <div style="font-weight: bold; font-size: 14px; margin-bottom: 10px; color: #243B53;">Signal Quality Status</div>
            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
                <span style="width: 12px; height: 12px; border-radius: 50%; background: {quality_color}; display: inline-block;"></span>
                <strong style="text-transform: uppercase; color: {quality_color};">{result['quality']}</strong>
            </div>
            <div style="font-size: 13px; color: #555;">
                {escape(result.get('quality_reason', ''))}
            </div>
        </div>
    </div>
    
    <div class="section-title">Evidence-Based Reasoning</div>
    <div style="background: #f9fbfd; border: 1px solid #dceaf6; padding: 15px; border-radius: 8px; font-size: 14px; color: #243b53; text-align: justify; margin-bottom: 25px;">
        {reasoning_text}
    </div>
    
    <div class="section-title">Acoustic Evidence Heatmap Overlay</div>
    <div style="text-align: center; margin-bottom: 25px;">
        <img src="data:image/png;base64,{img_b64}" alt="Mel Spectrogram Evidence Heatmap" style="max-width: 100%; border-radius: 6px; border: 1px solid #ddd;" />
        <div style="font-size: 11px; color: #666; margin-top: 6px;">
            Red marks the seconds that influenced the result most. Dashed lines mark the strongest one.
        </div>
    </div>
    
    {f'<div class="section-title">Segment Timeline</div>' if cycles_html else ''}
    {f'''<table style="width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 20px;">
        <thead>
            <tr style="background: #f5f7fa; border-bottom: 2px solid #ddd;">
                <th style="padding: 6px;">Segment</th>
                <th style="padding: 6px;">Time Interval</th>
                <th style="padding: 6px;">Classified Feature</th>
            </tr>
        </thead>
        <tbody>
            {cycles_html}
        </tbody>
    </table>''' if cycles_html else ''}
    
    <div class="disclaimer-footer">
        <strong>IMPORTANT CLINICAL DISCLAIMER:</strong><br/>
        EchoAssist is an acoustic decision support tool intended solely for clinical research and reference purposes. 
        It analyzes and describes acoustic lung sound characteristics only. This software does NOT output a medical diagnosis, 
        and should never replace professional medical judgment, physical examination, or diagnostic procedures.
    </div>
</div>

</body>
</html>
"""
    return html_content


def generate_report(result: dict, audio_name: str) -> str:
    """Save the report in reports/ and return its path (used by app.py)."""
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(audio_name).stem).strip("_") or "recording"
    report_path = reports_dir / f"echoassist_report_{slug}_{int(time.time())}.html"
    report_path.write_text(build_report_html(result, audio_name), encoding="utf-8")
    return str(report_path)
