# Reconstructing AFM force curves from fewer readings

**ML for Microscopy Hackathon 3 · Nanosurf challenge 1.14 · Basel**
[Measured results](results/) · [Methods](docs/methods.md) · [Run the code](docs/reproduce.md)

**With 50 of 150 readings, we reconstructed 98.14% of the curves within our experimental limits.** Keeping every third reading gave 88.45% on the same 20 kHz SBS polymer scan.

Each pixel in this atomic force microscope (AFM) image holds a force curve. As the probe approaches and withdraws, the force can change sharply. Evenly spaced readings sometimes miss the highest force or the dip on the way back. We kept all 65,536 pixels and changed which readings we kept *inside* each curve.

![Measured SBS map. With 30, 50 and 75 points, adaptive sampling passed 88.35%, 98.14% and 99.90% of curves. Uniform sampling passed 55.55%, 88.45% and 96.29%.](figures/sampling.png)

*One 256 × 256 forward map. Left shows the fraction of curves meeting every limit. Right counts pixels that missed one particular feature, the lowest force in the second half of the cycle. Lower is better on the right.* [Counts](results/map.csv)

## Which readings matter?

We used 512 complete example curves to find where the maximum and late minimum usually occur. We reserved positions around those features and used the remaining positions to reduce uncertainty elsewhere. A linear model learned how readings vary together and filled the gaps. Each test curve was excluded from its own training set.

For each curve, we compared the reconstruction with the original recording. We allowed **0.15 nN** root mean square error across the curve, **0.50 nN** at any single reading, and **0.10 nN** each for the maximum and late minimum. These are study limits. The late minimum is a feature of the signal, and interpreting it as adhesion would need separate validation.

## Where the choice made a difference

At **30 readings**, 22,635 pixels passed only with adaptive sampling. Another 1,139 passed only with uniform sampling. That leaves a net gain of **21,496 curves** at the same reading budget.

![Paired measured outcomes at 30 points. The left graph varies the tolerance for the late minimum alone. The table counts whole curves using fixed study limits.](figures/paired.png)

At the 0.10 nN limit, adaptive sampling cut late-minimum misses from **11,880 to 4,936**. With a much looser 0.50 nN limit, uniform sampling had 73 fewer misses (267 versus 340). The advantage depends on how closely that feature needs to match. [Paired counts at nine tolerances](results/paired.csv)

Across [six 20 kHz SBS scans](results/within_scan.csv), we also tested 512 held-out curves per scan with half the readings kept. Adaptive sampling with linear regression gave **99.67%** within limits. With alternating readings, linear regression gave 97.07%, Fourier interpolation 87.86%, a residual neural network 77.00% and a variational bottleneck network 0.13%. The first comparison changes the sampling pattern. The other four share the same inputs.

## How much space did it save?

In a separate offline storage test we trained on **512 incomplete curves per scan**. We varied which half of the readings the model could see. Each position appeared in 256 examples. We compressed half the readings with SZ3, predicted the rest and compared the decoded curves with the originals. We kept a full copy of any curve that exceeded a limit.

| Five scans, both directions | Size | Largest observed point error |
|---|---:|---:|
| Original 16-bit deflection channel | 94.90 MB | Reference |
| Lossless delta coding and Zstandard | 47.47 MB | Exact |
| SZ3 on every force reading | 17.16 MB | 0.099 nN |
| **Adaptive sampling, regression and SZ3** | **10.04 MB** | **0.500 nN** |

**89.4% less space for this channel.** The total includes model weights, selected positions and full copies. Other microscope channels are outside this comparison. SZ3 alone had a tighter worst error. [Byte counts](results/storage.csv)

Of 655,290 valid curves, **99.47%** met the limits before correction, averaged over three runs. On curves kept compressed, the mean absolute error at predicted positions was **0.088 nN**. We retained 70 curves with unusable baselines without scoring them. The safeguard requires the original scan, so this experiment establishes storage savings only.

## Can a model trained at other frequencies fill the gaps?

We trained on 20, 40 and 80 kHz SEBS polymer scans. **No 60 kHz curves were used for training.** Given alternating readings at 60 kHz (25 of 50), a neural network reconstructed **50.06%** of curves within limits. Adding features for contact, relaxation and probe motion raised that to **55.02%**. [All four held-out tests](results/transfer.csv)

With **no force readings** from the target scan, [none of 28 predictions](results/mean_curves.csv) of the mean curve met all four limits. Predicting a single property was more promising.

![Measured and predicted scan medians. Mean absolute error was 0.064 nN for maximum force and 1.605 nN for the late minimum. Vertical scales differ.](figures/properties.png)

For each frequency we fitted a straight line to the other three [scan medians](results/properties.csv). The maximum force was already constrained by a 5 nN setpoint. The line reduced mean absolute error by 62% compared with always predicting 5 nN. The late minimum was much harder to predict. There was only one SEBS scan per frequency and drive amplitude also changed.

## Check the numbers or try your own data

From a clone with Python 3.12 in a fresh environment, run

```bash
python -m pip install -r requirements.txt
python reproduce.py --verify-results
python reproduce.py --demo
```

The first command after installation checks the published arithmetic against aggregate experimental counts. The demo runs the algorithm on a simulated surface. **All results above come from AFM recordings.** The recordings, individual curves, maps, calibration and trained weights remain private. An independent rerun of the measured benchmarks requires access to those recordings.

[Input format and tests](docs/reproduce.md) · [Interactive walkthrough](examples/walkthrough.ipynb) · [How the experiments differ](docs/methods.md)

<details>
<summary>See a simulated pixel and its reconstructed curve</summary>

![Simulation only. A marked pixel on a synthetic surface and a force versus nominal travel curve with retained readings and reconstruction.](figures/one-pixel.png)

The simulator illustrates why a position can appear twice, once on approach and once on withdrawal. Nominal travel differs from tip–sample separation.

</details>

### Acknowledgements

We thank the Nanosurf mentors for instrument access and feedback during the Basel hackathon. See the [WaveMode measurement principle](https://pmc.ncbi.nlm.nih.gov/articles/PMC12508714/#smll70484-fig-0001) and the [SZ3 compressor](https://github.com/szcompressor/SZ3).
