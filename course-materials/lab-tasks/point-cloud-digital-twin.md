# Lab task: mini digital twin

Session of 11 December 2026 · individual or in pairs · about 45 minutes

## Idea

A digital twin is a 3D copy of a real place that you keep comparing with
reality. In this lab you take two scans of the same scene, fit them
together, and let the computer mark what changed between them.

The script runs the whole pipeline from the lecture: downsample, clean,
align roughly, refine with ICP, merge, build a mesh, compare.

## Setup

You need Open3D once:

```
pip install open3d
```

Run everything from the top folder of the repo. Each 3D window shows one
step. Look at it, turn it with the mouse, then close it to continue.
Results are saved to `output/`.

## Part 1: run it (10 min)

```
python src/mini_digital_twin.py
```

There is only one scan in the repo, `data/elephant.ply`. The script makes
the second scan itself: a copy that is rotated, shifted, and changed in one
place. You see five windows:

1. Both scans before alignment, orange and blue
2. Both scans after alignment
3. The merged cloud
4. The mesh
5. The change map: grey = same in both scans, red = changed

Write down from the terminal: the points before and after downsampling, the
ICP fitness, and the share of changed points.

## Part 2: break it (10 min)

```
python src/mini_digital_twin.py --skip-global
```

Now ICP starts from the raw pose, without the rough alignment first.

- What happens to the fitness?
- What does the change map look like, and why?
- Which slide of the lecture is this?

## Part 3: tune it (10 min)

The cell size of the voxel grid decides how many points are left.

```
python src/mini_digital_twin.py --voxel 0.02
python src/mini_digital_twin.py --voxel 0.03
python src/mini_digital_twin.py --voxel 0.1
```

For each one, note the number of points, the fitness, the number of
triangles in the mesh, and how long it takes.

- Which value gives the best-looking mesh?
- Which is the coarsest value where the alignment still works?
- Try a value of your own that breaks it.

Values below 0.02 take minutes. Add `--no-view` if you only want the
numbers.

## Part 4: make it yours (if you have time, or at home)

1. Scan a small scene with a phone scanning app that can export `.ply`:
   your desk, a shelf, a corner of the room.
2. Move, add or remove one object. Scan again from a different position.
3. Run the script on your two scans:

   ```
   python src/mini_digital_twin.py --a before.ply --b after.ply
   ```

4. Does the change map find what you changed? What else does it mark?

Your scan will have a different size than the elephant scene, so start by
trying a few `--voxel` values. A good first guess is one hundredth of the
longest side of your scene.

## To hand in

A screenshot of your change map, and three sentences: what the red points
are, what happened when you skipped the global step, and which voxel size
you would choose and why.

## To discuss afterwards

- ICP got stuck without the rough alignment. How would you align two
  scans roughly by hand?
- The change map marks some points that did not move. Where do they come
  from?
- Where would a real digital twin be useful: a building site, a museum, a
  film set?
