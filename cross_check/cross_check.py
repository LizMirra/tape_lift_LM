"""
Cross-check two particle detections of the same image against each other.

Method A ("self"):       background estimated from the image itself (blur).
Method B ("reference"):  background taken from a clean photo of the same tape.

What I've observed: A is better at outlining BIG particles but invents lots
of small ones that aren't real. B is stricter on small stuff. So the rules are:

1. BIG particles (equivalent area >= big_area_px) found by EITHER method are
   kept. If both found it, A's outline is used (better edges); if only B
   found it, B's outline is used.
2. Any smaller candidate lying mostly INSIDE a big particle is discarded --
   it's texture/halo/edge of the big particle, not separate dust.
3. Every remaining small candidate must be PROVEN by the other method:
   at least `min_agreement` of its pixels must be flagged by the other method
   too (allowing `tol_px` of misalignment) AND with the same sign of
   deviation (both say darker, or both say lighter). Otherwise it's rejected.
   Small candidates found only by B are also rejected -- A looks at the same
   pixels, and if it sees nothing there, that's no proof.

Everything is logged in an audit table (accepted AND rejected), so you can
look at what got thrown out and why instead of trusting the filter blindly.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure


def _sign_agreement(dev_a, dev_b):
    return np.sign(dev_a) == np.sign(dev_b)


def cross_check(mask_self, dev_self, mask_ref, dev_ref, big_area_px,
                min_agreement=0.5, tol_px=1, inside_big_fraction=0.5,
                min_agreement_big=0.0):
    """
    Returns (final_mask, rejected_mask, audit_df).

    final_mask    -- boolean mask of the particles that survived the checks
    rejected_mask -- boolean mask of candidates that were thrown out
    audit_df      -- one row per candidate: Origin, Decision, Reason,
                     Area_px, Agreement, CentroidX, CentroidY
    """
    shape = mask_self.shape
    lab_s = measure.label(mask_self)
    lab_r = measure.label(mask_ref)

    # Pixel-level proof maps: "the other method also flagged this pixel (or
    # a neighbour within tol_px) AND deviates in the same direction".
    agree = _sign_agreement(dev_self, dev_ref)
    ref_dilated = ndi.binary_dilation(mask_ref, iterations=tol_px) if tol_px > 0 else mask_ref
    self_dilated = ndi.binary_dilation(mask_self, iterations=tol_px) if tol_px > 0 else mask_self
    proven_by_ref = ref_dilated & agree    # evidence for self-found particles
    proven_by_self = self_dilated & agree  # evidence for reference-found particles

    rows = []
    rejected_mask = np.zeros(shape, dtype=bool)

    def add_row(origin, decision, reason, p, agreement):
        y, x = p.centroid
        rows.append({'Origin': origin, 'Decision': decision, 'Reason': reason,
                     'Area_px': int(p.area), 'Agreement': round(float(agreement), 3),
                     'CentroidX': round(float(x), 1), 'CentroidY': round(float(y), 1)})

    props_s = measure.regionprops(lab_s)
    props_r = measure.regionprops(lab_r)

    # --- Step 1: big particles from either method ---
    big_region = np.zeros(shape, dtype=bool)
    for p in props_s:
        if p.area >= big_area_px:
            rr, cc = p.coords[:, 0], p.coords[:, 1]
            ag = proven_by_ref[rr, cc].mean()
            if ag < min_agreement_big:
                rejected_mask[rr, cc] = True
                add_row('self', 'reject', 'big but not supported by background image', p, ag)
                continue
            big_region[rr, cc] = True
            add_row('self', 'accept', 'big particle (self outline used)', p, ag)
    for p in props_r:
        if p.area >= big_area_px:
            rr, cc = p.coords[:, 0], p.coords[:, 1]
            already = big_region[rr, cc].mean()
            if already >= 0.5:
                continue  # self already found it; its outline wins
            ag = proven_by_self[rr, cc].mean()
            if ag < min_agreement_big:
                rejected_mask[rr, cc] = True
                add_row('reference', 'reject', 'big but not supported by self estimate', p, ag)
                continue
            big_region[rr, cc] = True
            add_row('reference', 'accept', 'big particle found only with background image', p, ag)
    big_region = ndi.binary_fill_holes(big_region)

    # --- Step 2/3: small candidates ---
    accepted_small = np.zeros(shape, dtype=bool)

    for p in props_s:
        if p.area >= big_area_px:
            continue
        rr, cc = p.coords[:, 0], p.coords[:, 1]
        if big_region[rr, cc].mean() >= inside_big_fraction:
            add_row('self', 'reject', 'inside a big particle', p, 0.0)
            rejected_mask[rr, cc] = True
            continue
        agreement = proven_by_ref[rr, cc].mean()
        if agreement >= min_agreement:
            accepted_small[rr, cc] = True
            add_row('self', 'accept', 'confirmed by both methods', p, agreement)
        else:
            rejected_mask[rr, cc] = True
            add_row('self', 'reject', 'not confirmed by background image', p, agreement)

    for p in props_r:
        if p.area >= big_area_px:
            continue
        rr, cc = p.coords[:, 0], p.coords[:, 1]
        if big_region[rr, cc].mean() >= inside_big_fraction:
            continue  # already covered by the big particle; no need to log twice
        agreement = proven_by_self[rr, cc].mean()
        if agreement < min_agreement:
            rejected_mask[rr, cc] = True
            add_row('reference', 'reject', 'seen only with background image', p, agreement)
        # else: it overlaps a self candidate, which was already judged above.

    final_mask = big_region | accepted_small
    rejected_mask &= ~final_mask  # an outline that ended up kept shouldn't show as rejected

    audit = pd.DataFrame(rows, columns=['Origin', 'Decision', 'Reason', 'Area_px',
                                        'Agreement', 'CentroidX', 'CentroidY'])
    return final_mask, rejected_mask, audit


def summarize(audit):
    """Short printable summary of what the cross-check did."""
    if len(audit) == 0:
        return "Cross-check: no candidates from either method."
    lines = ["Cross-check summary:"]
    for (decision, reason), n in audit.groupby(['Decision', 'Reason']).size().items():
        lines.append(f"  {decision:>6}: {n:5d}  {reason}")
    return "\n".join(lines)
