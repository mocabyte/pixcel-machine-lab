# Lab task: measure your phone camera

Session of 11 December 2026 · individual or in pairs · about 40 minutes

## What this is about

Every camera has a number that says how strongly it magnifies: the focal
length **f**. With f you can turn pixels into real distances. The phone
maker knows it. You are going to measure it yourself.

The trick: you photograph a pattern whose size you know exactly, from
several angles. Because the pattern is known, the computer can work out
which camera must have taken the photos.

## What you need

- The printed checkerboard (`data/checkerboard_9x6_A4_25mm.pdf`), flat on
  a table or taped to cardboard. Each square is 25 mm.
- Your phone
- Your laptop with the repo
- A ruler

## Three rules, or it will not work

1. **Landscape only, 1x lens, no zoom.** Every photo the same way.
2. **JPG, not HEIC.** OpenCV cannot read iPhone HEIC files. AirDrop usually
   converts them. If you end up with `.heic` files, export them as JPG.
3. **The whole board in every photo,** with some white paper around it.

## Step 1: take 10 to 15 photos (10 min)

Leave the board on the table and move the phone. Every photo from a
different position:

- straight from above
- tilted from the left, from the right, from the front, from the back
- closer and further away
- with the board in a corner of the picture, not always in the middle

Fifteen different views are better than fifty similar ones. Sharp photos
only: hold still, and make sure there is enough light.

## Step 2: move the photos to your laptop (5 min)

Make a new folder `myboard` inside `src/` and put the photos in it.

## Step 3: let the computer work it out (5 min)

In a terminal, from the `src/` folder:

```
python camera_calibration.py solve --images myboard --square 25
```

The 25 is the size of one square in millimetres.

## Step 4: read the result (5 min)

| Line | What it means | What to expect |
|---|---|---|
| `fx`, `fy` | the focal length in pixels | nearly equal; around 3000 for a 12-megapixel photo |
| `cx`, `cy` | the centre of the image | close to half the width and half the height |
| `reprojection error` | how well the answer fits your photos | below 1 px is good |
| `worst view` | the photo that fits worst | delete it and solve again if the error is high |

Write **fx** and your phone model on the board.

If the script says it found the board in fewer than 6 photos, take more.
The usual reasons: the board is cut off, the photo is blurred, or there
is a strong reflection on the paper.

## Step 5: test it on the real world (10 min)

Now use your f to measure a distance with a single photo.

1. Stand a tissue pack (or any object) upright and measure its height with
   the ruler: **Y** in mm.
2. Take a photo of it from somewhere in the room. Same rules: landscape,
   1x. Do not measure the distance yet.
3. Open the photo on the laptop and find out how many pixels tall the
   object is: **y**. Any image viewer that shows pixel coordinates works.
4. Calculate:

   ```
   distance = f × Y ÷ y
   ```

5. Now measure the real distance with the ruler. How close were you?

Example: f = 3000 px, the pack is 105 mm tall and 210 px tall in the
photo. Distance = 3000 × 105 ÷ 210 = 1500 mm, so 1.5 m.

## To discuss

- Why is your f so much larger than the 800 px from the lecture?
- Do two phones of the same model get the same f?
- What happens to f if you switch to the wide-angle or the tele lens?
- Your distance in step 5 was a little off. Where could the error come
  from?
