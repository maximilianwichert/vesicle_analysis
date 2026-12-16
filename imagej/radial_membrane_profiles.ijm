// ============================================================================
//  Radial membrane profiles around a vesicle
//  FIJI / ImageJ 1.x macro
//
//  USE
//    1. Open the micrograph (calibrated, 0.16 nm/px).
//    2. Draw an OVAL selection that follows the OUTER membrane.
//       Hold Shift while dragging for a circle.
//    3. Run this macro and fill in the dialog.
//
//  OUTPUT (two files per vesicle, in the chosen folder)
//    <ID>_profiles.csv   one column per line, named <ID>-1, <ID>-2, ...
//                        same format as the existing exports, so the
//                        analysis pipeline reads it unchanged
//    <ID>_geometry.csv   vesicle ID, line number, angle, and the fitted
//                        ellipse parameters
//
//  CHECK BEFORE BATCH USE
//    Run it on one vesicle with "preview only" ticked. The lines are drawn
//    as a yellow overlay. Confirm that they cross the membrane roughly
//    perpendicularly and that each starts OUTSIDE and ends INSIDE.
// ============================================================================

#@ String  (label="Vesicle ID (e.g. 12)") vesID
#@ Integer (label="Number of lines", value=12, min=4, max=36) nLines
#@ Integer (label="Line width (px)", value=31) lineW
#@ Integer (label="Half profile length (px)", value=75) halfLen
#@ Boolean (label="Preview only (draw overlay, do not save)", value=false) previewOnly
#@ File    (label="Output folder", style="directory") outDir

// --- require an oval selection ---------------------------------------------
st = selectionType();
if (st != 1 && st != 3)
    exit("Draw an OVAL selection on the outer membrane first (selection type 1 or 3).");

// --- fit an ellipse to the selection ---------------------------------------
run("Set Measurements...", "area centroid fit redirect=None decimal=4");
run("Clear Results");
run("Measure");
getPixelSize(unit, pw, ph);

cx     = getResult("X", 0) / pw;        // centre, in PIXELS
cy     = getResult("Y", 0) / ph;
major  = getResult("Major", 0) / pw;    // full axis lengths, in PIXELS
minor  = getResult("Minor", 0) / pw;
ellAng = getResult("Angle", 0);         // degrees, ImageJ convention
aspect = major / minor;
rMean  = (major + minor) / 4.0;         // mean radius, in PIXELS

if (rMean - halfLen < 2)
    exit("Vesicle too small for this profile length. Reduce 'Half profile length'.");

// --- draw the lines ---------------------------------------------------------
Overlay.remove;
orig = getTitle();
angles = newArray(nLines);
first = true;

run("Line Width...", "line=" + lineW);

for (i = 0; i < nLines; i++) {
    th     = 2 * PI * i / nLines;
    angDeg = th * 180 / PI;
    angles[i] = angDeg;

    dx = cos(th);
    dy = sin(th);

    // OUTSIDE  ->  INSIDE, matching the existing convention
    x1 = cx + (rMean + halfLen) * dx;   y1 = cy + (rMean + halfLen) * dy;
    x2 = cx + (rMean - halfLen) * dx;   y2 = cy + (rMean - halfLen) * dy;

    makeLine(x1, y1, x2, y2);
    Overlay.addSelection("yellow");

    if (!previewOnly) {
        prof = getProfile();
        if (first) {
            Table.create("profiles");
            d = newArray(prof.length);
            for (k = 0; k < prof.length; k++) d[k] = k * pw;
            Table.setColumn("Distance_(" + unit + ")", d, "profiles");
            first = false;
        }
        Table.setColumn(vesID + "-" + (i + 1), prof, "profiles");
    }
}

run("Select None");
Overlay.show;

// --- save -------------------------------------------------------------------
if (!previewOnly) {
    Table.save(outDir + File.separator + vesID + "_profiles.csv", "profiles");
    close("profiles");

    Table.create("geometry");
    for (i = 0; i < nLines; i++) {
        Table.set("vesicle",      i, vesID,        "geometry");
        Table.set("line",         i, i + 1,        "geometry");
        Table.set("angle_deg",    i, angles[i],    "geometry");
        Table.set("centre_x_px",  i, cx,           "geometry");
        Table.set("centre_y_px",  i, cy,           "geometry");
        Table.set("major_px",     i, major,        "geometry");
        Table.set("minor_px",     i, minor,        "geometry");
        Table.set("aspect_ratio", i, aspect,       "geometry");
        Table.set("ellipse_angle_deg", i, ellAng,  "geometry");
        Table.set("radius_px",    i, rMean,        "geometry");
        Table.set("radius_nm",    i, rMean * pw,   "geometry");
        Table.set("line_width_px",i, lineW,        "geometry");
        Table.set("source_image", i, orig,         "geometry");
    }
    Table.save(outDir + File.separator + vesID + "_geometry.csv", "geometry");
    close("geometry");

    print("Saved " + vesID + ": " + nLines + " lines, radius " +
          d2s(rMean * pw, 1) + " " + unit + ", aspect " + d2s(aspect, 3));
}
