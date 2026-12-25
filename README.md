# Soft worm

A small game demo where the soft-body physics is the game. You are a soft worm simulated
with finite elements in [SOFA](https://www.sofa-framework.org/), and you move only by
using your own body: stretch, contract, bend, and make your head or tail sticky.

![The scripted player climbing the step](demo.gif)

There is one course: a step, a gap and a low block. Stretching makes the worm thinner,
which is how it fits under the block.

## Controls

| Key | What it does |
|---|---|
| `W` / `S` | stretch / contract |
| up / down | bend up / down |
| `A` (hold) | tail sticks to whatever it touches |
| `D` (hold) | head sticks to whatever it touches |
| `R` | restart |
| `Esc` | quit |

Get your whole body past the green line. You move like an inchworm: hold `A` + `W` to
reach forward, then `D` + `S` to pull your tail in.

## Running it

You need a SOFA build with the SofaPython3 plugin, and Python with `numpy`, `pygame`
and `PyOpenGL` (plus `Pillow` if you want to record a clip). The Python version must be
the one SofaPython3 was built for.

```
export SOFA_ROOT=/path/to/sofa/build
python worm.py
```

`python worm.py --verify` runs a scripted player through the course without a window and
reports whether it finishes.

## How it works

- The worm is a 17 x 4 x 2 grid of hexahedral finite elements (136 nodes), confined to a
  vertical plane, with frictional contact against the level.
- Muscles are forces written every frame from Python. They only ever pull: lengthwise
  fibres contract and bend the body, crosswise fibres squeeze it thinner so that it gets
  longer.
- A sticky end is a set of stiff springs that attach the touching nodes to where they are.
- SOFA does the simulation; a small pygame/OpenGL window does the drawing and the input.

On a laptop CPU the simulation runs at roughly 100 to 600 steps per second depending on
how much of the worm is in contact; the game needs 60.
