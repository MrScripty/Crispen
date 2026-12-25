# crispen-segment

Finds the outline of an object from a click and follows it between frames,
judges how near everything in a picture is, and finds faces.

`Model` runs SAM 2.1 (small), which suggests several outlines for a point: a
shirt, or the person in it. `select` picks the one that fits all points, and
`follow` finds the object again near where it should be in the next picture.
Both take the suggestions through a closure, and anything that implements
`Segment` can stand in for `Model`. `Model::open_with` lets the program run the
slow half, the encoder, in another way; `crispen` runs it on the graphics card.

`DepthModel` runs Depth Anything V2 (small), and `SeeDepth` is what a stand-in
implements. Its numbers have no unit: higher is nearer, within one picture.

`FaceModel` runs YuNet, `FindFaces` is its stand-in's trait, and `Face::outline`
draws the skin, eyes or lips of what it finds.

The model files are fetched with `make models` and are checked against a hash
before they are read. `CRISPEN_MODELS=folder cargo test` also tests the real
models.
