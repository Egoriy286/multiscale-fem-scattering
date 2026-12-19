// Filled inclusions in [-2,2]^2. Parameters may be supplied with -setnumber.
SetFactory("OpenCASCADE");
If (!Exists(h_default))
  h_default = 0.04;
EndIf
DefineConstant[
  n_coarse = {10, Min 1, Step 1, Name "GMSFEM/n_coarse"},
  h = {h_default, Min 0.0001, Name "GMSFEM/h"}
];

// Original image coordinates: x = CX*0.004-2, y = 2-CY*0.004.
cx[] = {615,450,525,625,350,450,550,675,350,525,450,600,
        675,525,425,475,550,625,350,425,635,500,575,335};
cy[] = {285,325,325,325,375,400,400,400,475,475,500,500,
        500,525,575,575,600,600,625,650,665,675,675,715};
ss[] = {10,25,25,25,25,50,50,25,25,25,50,50,
        25,25,25,25,50,25,25,25,10,25,25,10};

cells[] = {};
For j In {0:n_coarse-1}
  For i In {0:n_coarse-1}
    s = news;
    Rectangle(s) = {-2+4*i/n_coarse, -2+4*j/n_coarse, 0,
                    4/n_coarse, 4/n_coarse};
    cells[] += {s};
  EndFor
EndFor
inclusions[] = {};
For k In {0:23}
  s = news;
  Disk(s) = {cx[k]*0.004-2, 2-cy[k]*0.004, 0, ss[k]*0.002};
  inclusions[] += {s};
EndFor
fragments[] = BooleanFragments{ Surface{cells[]}; Delete; }
                             { Surface{inclusions[]}; Delete; };

// Materials are assigned by geometry.py using interior points of these
// trimmed OCC faces. Bounding boxes alone cannot distinguish annuli.
eps = 1.e-6;
left[] = Curve In BoundingBox{-2-eps,-2-eps,-eps,-2+eps,2+eps,eps};
right[] = Curve In BoundingBox{2-eps,-2-eps,-eps,2+eps,2+eps,eps};
top[] = Curve In BoundingBox{-2-eps,2-eps,-eps,2+eps,2+eps,eps};
bottom[] = Curve In BoundingBox{-2-eps,-2-eps,-eps,2+eps,-2+eps,eps};
Physical Curve("left", 11) = {left[]};
Physical Curve("right", 12) = {right[]};
Physical Curve("top", 13) = {top[]};
Physical Curve("bottom", 14) = {bottom[]};
// h controls the background, not a lower bound on curved interfaces.
// 32 points per complete circle keep the linear polygon area error below 1%,
// including the three smallest inclusions (radius 0.02).
Mesh.MeshSizeMin = Min(h/10, 2*Pi*0.02/32);
Mesh.MeshSizeMax = h;
Mesh.MeshSizeFromCurvature = 32;
Mesh.MinimumCirclePoints = 32;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 4.1;
Mesh.Binary = 0;

Field[1] = Ball;
Field[1].XCenter = 0.45999999999999996;
Field[1].YCenter = 0.8599999999999999;
Field[1].Radius = 0.023;
Field[1].VIn = 0.0015;
Field[1].VOut = 0.008;
Field[1].Thickness = 0.024;

Field[2] = Ball;
Field[2].XCenter = -0.19999999999999996;
Field[2].YCenter = 0.7;
Field[2].Radius = 0.053000000000000005;
Field[2].VIn = 0.0015;
Field[2].VOut = 0.008;
Field[2].Thickness = 0.024;

Field[3] = Ball;
Field[3].XCenter = 0.10000000000000009;
Field[3].YCenter = 0.7;
Field[3].Radius = 0.053000000000000005;
Field[3].VIn = 0.0015;
Field[3].VOut = 0.008;
Field[3].Thickness = 0.024;

Field[4] = Ball;
Field[4].XCenter = 0.5;
Field[4].YCenter = 0.7;
Field[4].Radius = 0.053000000000000005;
Field[4].VIn = 0.0015;
Field[4].VOut = 0.008;
Field[4].Thickness = 0.024;

Field[5] = Ball;
Field[5].XCenter = -0.5999999999999999;
Field[5].YCenter = 0.5;
Field[5].Radius = 0.053000000000000005;
Field[5].VIn = 0.0015;
Field[5].VOut = 0.008;
Field[5].Thickness = 0.024;

Field[6] = Ball;
Field[6].XCenter = -0.19999999999999996;
Field[6].YCenter = 0.3999999999999999;
Field[6].Radius = 0.10300000000000001;
Field[6].VIn = 0.0015;
Field[6].VOut = 0.008;
Field[6].Thickness = 0.024;

Field[7] = Ball;
Field[7].XCenter = 0.20000000000000018;
Field[7].YCenter = 0.3999999999999999;
Field[7].Radius = 0.10300000000000001;
Field[7].VIn = 0.0015;
Field[7].VOut = 0.008;
Field[7].Thickness = 0.024;

Field[8] = Ball;
Field[8].XCenter = 0.7000000000000002;
Field[8].YCenter = 0.3999999999999999;
Field[8].Radius = 0.053000000000000005;
Field[8].VIn = 0.0015;
Field[8].VOut = 0.008;
Field[8].Thickness = 0.024;

Field[9] = Ball;
Field[9].XCenter = -0.5999999999999999;
Field[9].YCenter = 0.09999999999999987;
Field[9].Radius = 0.053000000000000005;
Field[9].VIn = 0.0015;
Field[9].VOut = 0.008;
Field[9].Thickness = 0.024;

Field[10] = Ball;
Field[10].XCenter = 0.10000000000000009;
Field[10].YCenter = 0.09999999999999987;
Field[10].Radius = 0.053000000000000005;
Field[10].VIn = 0.0015;
Field[10].VOut = 0.008;
Field[10].Thickness = 0.024;

Field[11] = Ball;
Field[11].XCenter = -0.19999999999999996;
Field[11].YCenter = 0.0;
Field[11].Radius = 0.10300000000000001;
Field[11].VIn = 0.0015;
Field[11].VOut = 0.008;
Field[11].Thickness = 0.024;

Field[12] = Ball;
Field[12].XCenter = 0.3999999999999999;
Field[12].YCenter = 0.0;
Field[12].Radius = 0.10300000000000001;
Field[12].VIn = 0.0015;
Field[12].VOut = 0.008;
Field[12].Thickness = 0.024;

Field[13] = Ball;
Field[13].XCenter = 0.7000000000000002;
Field[13].YCenter = 0.0;
Field[13].Radius = 0.053000000000000005;
Field[13].VIn = 0.0015;
Field[13].VOut = 0.008;
Field[13].Thickness = 0.024;

Field[14] = Ball;
Field[14].XCenter = 0.10000000000000009;
Field[14].YCenter = -0.10000000000000009;
Field[14].Radius = 0.053000000000000005;
Field[14].VIn = 0.0015;
Field[14].VOut = 0.008;
Field[14].Thickness = 0.024;

Field[15] = Ball;
Field[15].XCenter = -0.30000000000000004;
Field[15].YCenter = -0.30000000000000027;
Field[15].Radius = 0.053000000000000005;
Field[15].VIn = 0.0015;
Field[15].VOut = 0.008;
Field[15].Thickness = 0.024;

Field[16] = Ball;
Field[16].XCenter = -0.09999999999999987;
Field[16].YCenter = -0.30000000000000027;
Field[16].Radius = 0.053000000000000005;
Field[16].VIn = 0.0015;
Field[16].VOut = 0.008;
Field[16].Thickness = 0.024;

Field[17] = Ball;
Field[17].XCenter = 0.20000000000000018;
Field[17].YCenter = -0.3999999999999999;
Field[17].Radius = 0.10300000000000001;
Field[17].VIn = 0.0015;
Field[17].VOut = 0.008;
Field[17].Thickness = 0.024;

Field[18] = Ball;
Field[18].XCenter = 0.5;
Field[18].YCenter = -0.3999999999999999;
Field[18].Radius = 0.053000000000000005;
Field[18].VIn = 0.0015;
Field[18].VOut = 0.008;
Field[18].Thickness = 0.024;

Field[19] = Ball;
Field[19].XCenter = -0.5999999999999999;
Field[19].YCenter = -0.5;
Field[19].Radius = 0.053000000000000005;
Field[19].VIn = 0.0015;
Field[19].VOut = 0.008;
Field[19].Thickness = 0.024;

Field[20] = Ball;
Field[20].XCenter = -0.30000000000000004;
Field[20].YCenter = -0.6000000000000001;
Field[20].Radius = 0.053000000000000005;
Field[20].VIn = 0.0015;
Field[20].VOut = 0.008;
Field[20].Thickness = 0.024;

Field[21] = Ball;
Field[21].XCenter = 0.54;
Field[21].YCenter = -0.6600000000000001;
Field[21].Radius = 0.023;
Field[21].VIn = 0.0015;
Field[21].VOut = 0.008;
Field[21].Thickness = 0.024;

Field[22] = Ball;
Field[22].XCenter = 0.0;
Field[22].YCenter = -0.7000000000000002;
Field[22].Radius = 0.053000000000000005;
Field[22].VIn = 0.0015;
Field[22].VOut = 0.008;
Field[22].Thickness = 0.024;

Field[23] = Ball;
Field[23].XCenter = 0.30000000000000027;
Field[23].YCenter = -0.7000000000000002;
Field[23].Radius = 0.053000000000000005;
Field[23].VIn = 0.0015;
Field[23].VOut = 0.008;
Field[23].Thickness = 0.024;

Field[24] = Ball;
Field[24].XCenter = -0.6599999999999999;
Field[24].YCenter = -0.8599999999999999;
Field[24].Radius = 0.023;
Field[24].VIn = 0.0015;
Field[24].VOut = 0.008;
Field[24].Thickness = 0.024;
Field[25] = Min;
Field[25].FieldsList = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24};
Background Field = 25;
