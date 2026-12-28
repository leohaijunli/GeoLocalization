# Adaptive Tile Shifts and Directional Information Fusion for Aerial Visual–Inertial Geolocation

## Abstract

Over water, the few features that survive image-to-map matching often lie along a narrow shoreline. A pose can then meet an inlier threshold while constraining motion much more strongly in one horizontal direction than in the other. We study whether changing the map crop at a fixed scale can improve the geometric evidence available to an aerial navigation filter. An inertial prior directs the search over tiles and orientations. Local pose availability, inlier count and image coverage determine whether to test one additional shifted crop. We estimate the potential reduction in uncertainty along the weakest horizontal axis before pooling correspondences and pass the final pose information to an error-state Kalman filter (ESKF).

On three 31 s development clips from Leaving the City (LTC), horizontal root mean square error was 3.10 m over shoreline water, 5.36 m in forest and 2.95 m in a suburban area. All 96 queries yielded positions. Pooled 3D RMSE was 4.20 m, horizontal CEP95 was 6.75 m and 93 spatial errors were within 10 m. The largest shoreline error was 7.49 m. All three errors above 10 m occurred during the first five forest queries. Disabling tile shifts raised shoreline RMSE to 4.57 m. Heading priority reduced match pairs by 30.1% at a cost of 0.03 m in pooled RMSE. In summer, the forest yielded 9 positions in 12 attempts. All 12 suburban estimates were available, but only five horizontal and three spatial errors were within 10 m. These development results assume zero processing delay in the navigation loop.

**Keywords**　aerial geolocation, visual–inertial navigation, orthophotos, tile search, directional observability, seasonal revisits

## 1　Introduction

An aircraft navigating without satellite updates can propagate its state using inertial measurements and constrain drift by matching downward-looking imagery to a georeferenced map. The flight path determines what the camera can see. The map partition also determines which of those features the matcher can use together. A tile may contain only a short section of a riverbank. Moving its boundary inland can bring a road junction into the same reference image, changing the geometry even though the query is unchanged.

This observation leads to three questions. When is another map crop worth testing? How can a solver distinguish complementary observations from repeated matches in the overlap? How should a navigation filter use a visual pose that constrains only some directions reliably? We examine these decisions in a closed loop. We report differences among sites separately from repeat flights over the same maps, so the seasonal comparison does not depend on comparing a winter lake with an autumn suburb.

<!-- page -->
## 2　Related work and motivation

### 2.1　From seasonal retrieval to local evidence

Kinnari et al. [1] use learned season-invariant descriptors to localize an aircraft on a large map. Sarlin et al. [2] narrow the domain for local feature matching through hierarchical retrieval. Both approaches illustrate the value of identifying a likely region before solving for pose. Even a correctly retrieved region can yield poor local evidence when a crop boundary splits the few stable landmarks across multiple tiles.

The LTC recordings of Schleiss et al. [3] provide repeat flights and land-cover annotations. They make two different questions accessible. One concerns terrain-dependent failure along a route. The other concerns a revisit to the same map, where the route, illumination and appearance of vegetation may all change. We keep these comparisons distinct.

### 2.2　From image matches to geometric constraints

SIFT [4] uses scale-space extrema and local gradients. DISK [5] and XFeat [6] explore learned feature selection and lightweight extraction. ALIKED [7] uses deformable feature description, while RaCo [8] studies keypoint ranking and positional uncertainty. LightGlue [9] uses context from both images to match features. We fix the extractor and matcher in the navigation experiments. This lets us study how the reference crop changes the geometric evidence presented to the solver.

Wang et al. [10] combine orthophotos, a digital surface model and learned matching for aerial space resection. A small reprojection residual supports internal consistency, yet points along a narrow strip can have little sensitivity to displacement in one direction. Combining windows also introduces a risk. The same feature can enter the solver more than once through overlapping reference imagery, increasing apparent precision. These observations motivate separate decisions about acquiring a new crop and admitting its correspondences to a joint solve.

### 2.3　From uncertainty to a search decision

Vakhitov et al. [11] incorporate uncertainty in image measurements and three-dimensional features into camera pose estimation. We propagate map height uncertainty locally and eliminate height and attitude to inspect the resulting horizontal error ellipse. Its major axis provides a criterion for scheduling a joint solve and for screening weak poses. The local perturbation formulation of error-state filtering [12] then allows the directional information to enter the state update.

The proposed method uses image coverage as a low-cost trigger, evaluates geometric gain in three dimensions, and tests the consequence in navigation coordinates. The resulting state changes the next search region. Freezing an old trajectory as the prior would suppress that feedback, so the module comparisons rerun the closed loop.

<!-- page -->
## 3　Proposed Method

### 3.1　System boundary and timing

Within a known map extent, the system estimates body position and orientation. Online inputs comprise grayscale images, inertial measurement unit (IMU) readings, camera intrinsics and distortion parameters, and a rigid camera-to-body transform. The map provides an orthophoto and a digital surface model (DSM). Semantic annotations select and describe the clips. The reference inertial navigation system (INS) trajectory is reserved for scoring. Initial search covers the supplied extent, so knowing the map region is part of the task.

| Shore · Winter · 75100 | Forest · Winter · 109500 | Suburb · Autumn · 176400 |
|---|---|---|
| ![Shore · Winter · 75100](photos/2022-02-23-11-45-35_75100.png) | ![Forest · Winter · 109500](photos/2022-02-23-11-45-35_109500.png) | ![Suburb · Autumn · 176400](photos/2022-10-19-14-14-59_176400.png) |

**Figure 1. First query in each region.** Images retain the original camera orientation. Labels give source frames for the flights in Table 2c. Using the first query avoids selecting examples based on their errors or match counts.

The filter first propagates the preceding state to exposure time using the IMU. If a prior is available, the camera extrinsics transform both pose and covariance into the camera convention. For lever arm b, body rotation R and body position p, the camera centre and its pose covariance satisfy

$$
p_c=p+Rb,\qquad P_c=G P_{pose}G^T,\qquad G_{p\theta}=-R[b]_\times .
$$

Here G is the local Jacobian of the body-to-camera pose transformation. The off-diagonal block accounts for displacement of the camera centre due to angular error. Ignoring that term would alter the uncertainty assigned to the projected search area.

**Table 1. Information available during a query and the resulting decisions.**

| Step | Available evidence | Decision |
|---|---|---|
| Propagation | Delivered observations and IMU | Form prior or restart search if stale |
| Retrieval | Prior, map and camera | Select tiles and rotations, optionally shift |
| Verification | Matches and DSM | Estimate poses and evaluate joint solving |
| Selection | Geometry and prior | Prefer strict poses, corroborate weak ones |
| Fusion | Admitted measurements | Correct state and record the output |

Only information available at the current query can affect the next prediction. Before initialization there may be no position to report. After initialization the system can return a propagated position even if no absolute visual measurement arrives. Visual fix counts and navigation availability therefore measure different events.

<!-- page -->
### 3.2　Hierarchical search and adaptive tile shifting

We partition the orthophoto into 550 m squares with a maximum stride of 275 m. The first two queries search the entire supplied area. Later queries project the camera footprint onto the surface and pad its bounding box. The ordinary local search selects up to four intersecting tiles in order of centre distance. A wide prior uses padding of at least 50 m or three times the largest horizontal standard deviation, whichever is larger, and removes the four-tile cap. A failed projection permits a full search.

The search considers four quarter turns. On local failure with a rotation uncertainty proxy of at most 10°, it first retries the predicted orientation over a larger area. When this produces neither poses nor weak records, the remaining turns are tested. The proxy is the square root of the largest eigenvalue of the attitude covariance and conservatively represents heading uncertainty.

The query has a nominal long edge of 448 pixels and reference crops have 640 pixels per side. Mutual nearest-neighbour counts shortlist up to 40 rotation–tile pairs. A homography fitted by random sample consensus [13] ranks the shortlist. On the leading pair we examine the refined matches. An extra crop is eligible if there is no strict local pose, fewer than 50 homography inliers, or an inlier convex hull covering less than 25% of the image. During global bootstrap, an available anchor directly enables the extra crop.

![Example of the shifted orthophoto window](ltc_shift_geometry.png)

**Figure 2. Map crops for shoreline frame 75200.** Cyan and orange mark the anchor and shifted windows. One strict local solution existed, but only 41 homography inliers supported the leading pair, triggering the second crop.

Each axis moves by 37.5% of the tile width towards the map centre, clipped to the valid extent. At 0.2 m per pixel the rounded displacement is 1031 pixels or 206.2 m per axis, about 291.6 m diagonally before clipping. At most one extra crop is matched per frame, at the selected orientation. Scale stays fixed. We chose the fraction and trigger thresholds during development and retained them across sites.

<!-- page -->
### 3.3　Joint pose estimation and directional gain

The perspective-n-point (PnP) problem uses 3D points and their image projections to recover camera pose. Sampling the DSM at matched map coordinates gives correspondences between image pixels and 3D points. Each tile is solved independently by random sampling with an AP3P minimal solver, at most 2500 iterations, a confidence parameter of 0.999 and an 8-pixel reprojection threshold. A minimum of 20 raw inliers is required. Levenberg–Marquardt refinement precedes recomputation of the inlier set. This lower bound on 3D pose support serves a different purpose from the 50 homography inliers used to trigger another crop.

Let J be the reprojection Jacobian with respect to the six pose coordinates and j the derivative with respect to map height. Assuming locally independent pixel and height errors, we use a pixel noise scale and a height standard deviation of 1.5 m to construct the information matrix

$$
C_i=\sigma_{px}^2 I_2+\sigma_z^2 j_{z,i}j_{z,i}^{T},\qquad F=\sum_i w_i J_i^T C_i^{-1} J_i .
$$

We estimate the pixel scale as 1.4826 times the median residual norm with a 1.5 pixel floor. Huber weights use a transition at twice this heuristic scale. Partition the perturbation into horizontal position a and the remaining height and rotation coordinates b. Marginalization gives horizontal information, covariance and the largest horizontal standard deviation

$$
S=F_{aa}-F_{ab}F_{bb}^{\dagger}F_{ba},\quad C_h=S^{-1},\quad s_h=\sqrt{\lambda_{\max}(C_h)} .
$$

The dagger denotes the pseudoinverse. If either eigenvalue of S fails the numerical positivity test, a finite horizontal bound is unavailable. Equal 3D position ranks can correspond to loss of height or loss of northing, making rank alone insufficient.

With two or more match groups at one orientation, a strict anchor permits a preliminary gain test. We remove repeated query locations and conflicting assignments, then linearize the additional reprojection-consistent points at the anchor. Their information increment gives the predicted fractional reduction

$$
g=1-\frac{s_h(F+\Delta F)}{s_h(F)} .
$$

A defined, nonpositive gain skips joint solving. An absent anchor or unresolved gain still permits a geometric attempt. The joint solver averages correspondences in common four-dimensional bins of 2 pixels and 5 m. Against a comparable strict anchor, a strict joint solution must reduce the largest horizontal variance and leave the old covariance minus the new one positive semidefinite. Only the information of the final solution enters fusion. Adding the predicted increment again would double count evidence.

For example, consider fixed principal axes with variances of 16 and 4 m². A joint solution with variances of 9 and 6 m² reduces the worst standard deviation from 4 to 3 m, but increases variance along the other axis. The positive semidefinite check excludes this substitution. This numerical illustration is separate from the measurements.

<!-- page -->
### 3.4　Candidate acceptance and inertial fusion

A strict solution must retain at least 30% inliers before and after refinement. Its median residual must not exceed 4 pixels, and its convex hull must cover at least 10% of the image and contain the principal point. Inliers must occupy at least four grid cells. Reliable shoreline correspondences may all lie on one side, so physically feasible candidates that miss the strict tests have a separate recovery path.

A weak candidate still requires 20 inliers. It must reach a 20% inlier ratio, a median residual no greater than 7 pixels, 6% hull coverage, three occupied cells, effective position rank of at least two and a worst horizontal standard deviation at most 50 m. It then needs support from either a cluster within 20 m containing at least two distinct tiles or a consistent propagated prior. A joint solution cannot vote as an additional tile. The horizontal innovation test for prior support is

$$
d^2=(p_v-p_c)_{EN}^{T}(C_h+P_{c,EN})^{-1}(p_v-p_c)_{EN}\leq 9.21034 .
$$

The absolute horizontal gate is 100 m. The angular discrepancy may not exceed the larger of 10° and twice the predicted angular standard deviation. Shared map errors and prior-guided selection limit any probabilistic interpretation of the nominal gate.

When a strict, unambiguous single-tile anchor has at least 60 inliers, the system protects it unless another leading pose improves the median residual without losing hull coverage. This rule acts on candidates after solving. It does not terminate joint estimation at 60 inliers.

### 3.5　Information update and missing observations

The error state includes position, velocity, local rotation, accelerometer bias and gyroscope bias. IMU propagation runs at 200 Hz. An extrinsic Jacobian transforms camera information into body pose information Λ. Let P denote state covariance, H the pose selector and r the residual combining position difference and a rotation logarithm. Before robust weighting and attitude reset, the update is

$$
A=(I+\Lambda HPH^T)^{-1}\Lambda,\quad \delta x=PH^T A r,\quad P^+=P-PH^T AHP .
$$

A direction without direct measurement support can make Λ singular. This update avoids inverting Λ while still allowing cross-covariances to correct velocity and biases. A Cholesky factorization supports computation, and a normalized innovation check downweights or rejects inconsistent fixes. For ambiguous observations, the system evaluates candidates and their quality with the propagated state. If individual frames fail before initialization, a separate 4 s window combines matches and relative IMU motion to fit an initial position, orientation and velocity. Its support spans frames, so individual images can fall below the single-frame inlier gate. Within 4 s of initialization, new fixes can refine the initial velocity subject to a 70 m/s speed ceiling. When an absolute pose is unavailable, short-window geometry or optical-flow velocity can support propagation. These auxiliary updates do not count as new absolute fixes.

<!-- page -->
## 4　Data and evaluation protocol

### 4.1　Aircraft, camera and inertial measurements

The LTC project [3] describes a microlight aircraft carrying a global-shutter grayscale camera. The 1600 × 1100 pixel frames were recorded at 50 Hz and inertial data at 200 Hz. The companion calibration study by Hölzemann and Schleiss [15] describes a FLIR BFS monochrome camera and an SBG Ellipse2-D integrated navigation system. This identifies the INS family without identifying its internal MEMS chips. That study sampled images at 5 Hz for calibration. We select one image per second for localization.

**Table 2a. Flight-specific calibration.** Focal lengths and principal points are in pixels. The lever arm is the norm of the camera translation in body coordinates. Winter shoreline and forest share the first row. The first translation vector is (16.23, 5.45, 180.91) mm. Computation uses the full extrinsics for each flight.

| Date | fx (px) | fy (px) | cx (px) | cy (px) | Lever arm (mm) |
|---|---:|---:|---:|---:|---:|
| 2022-02-23 | 1320.03 | 1319.33 | 800.96 | 560.65 | 181.72 |
| 2022-06-10 | 1321.16 | 1321.61 | 800.97 | 560.43 | 181.53 |
| 2022-06-14 | 1320.64 | 1319.42 | 800.68 | 560.91 | 181.64 |
| 2022-10-19 | 1320.77 | 1319.98 | 800.70 | 560.92 | 181.69 |
| 2024-01-29 | 1320.62 | 1319.06 | 800.86 | 561.05 | 181.68 |

We use a pinhole projection with two radial and two tangential distortion terms. For the first flight, k₁, k₂, p₁ and p₂ are approximately −0.143965, 0.126636, 0.000388 and −0.000037. Frame size and focal lengths give a nominal undistorted field of view of 62.4° × 45.3°. The projection uses the full distortion model. Focal length in pixels alone cannot determine lens focal length in millimetres. The released calibrations do not specify an airframe model, camera part number or lens model.

**Table 2b. Continuous-time IMU model.** Noise files agree across all five flights. Units follow the continuous-time filter model and the Kalibr convention [16].

| Parameter | Accelerometer | Gyroscope |
|---|---:|---:|
| White noise density | 6.4418 × 10⁻⁴ m/s²/√Hz | 8.3379 × 10⁻⁵ rad/s/√Hz |
| Bias random walk | 4.1757 × 10⁻⁵ m/s³/√Hz | 5.6628 × 10⁻⁶ rad/s²/√Hz |

The filter squares each intensity, repeats it across three axes and scales the resulting process noise by the propagation interval. These are model inputs. They do not specify full scale, bias instability or navigation accuracy.

<!-- page -->
### 4.2　Clips and map provenance

All flight observations, calibration data and reference trajectories come from LTC [3]. We query every 50th image of the 50 Hz grayscale sequence at its recorded timestamp. Images measure 1600 × 1100 pixels. Each clip starts independently. The regional study includes both endpoints of 31 s intervals, yielding 32 queries. The revisit study uses 12 queries per 11 s interval. The winter forest and autumn suburb observations are the first 12 queries of the corresponding regional runs. They contribute no additional independent observations.

**Table 2c. LTC clips.** Timestamps identify flights. The minimum share is the lowest target-class fraction across all source images in the interval, used for selection only.

| Site and season | Flight identifier | Source frames | Min. share | Use |
|---|---|---:|---:|---|
| Shore, winter | 2022-02-23-11-45-35 | 75100–76650 | 62.2% | Region |
| Forest, winter | 2022-02-23-11-45-35 | 109500–111050 | 72.1% | Both |
| Suburb, autumn | 2022-10-19-14-14-59 | 176400–177950 | 65.8% | Both |
| Suburb, winter | 2024-01-29-12-31-01 | 163900–164450 | 67.5% | Revisit |
| Suburb, summer | 2022-06-14-10-16-48 | 215700–216250 | 60.8% | Revisit |
| Forest, summer | 2022-06-10-10-42-22 | 167600–168150 | 96.2% | Revisit |

Geobasis NRW [14] supplies the reference maps. We use 2023 orthophotos at 0.2 m resolution and a 2025 DSM on a 0.5 m grid, in ETRS89 / UTM zone 32N with DHHN2016 heights. Orthophoto and DSM hashes match within each revisit group. Some map products postdate the flights. This offline evaluation therefore cannot establish what maps would have been available on each flight date.

### 4.3　Scoring

After freezing the output, we project the reference INS into the map frame and linearly interpolate at camera times. Let V contain the valid outputs and N denote all queries. Tables 4–8 retain the horizontal convention. Table 9 adds 3D errors.

$$
e_t=\|\hat p_{t,EN}-p^*_{t,EN}\|_2,\quad
\mathrm{RMSE}=\sqrt{\frac{\sum_{t\in V}e_t^2}{|V|}},\quad
R_{10}=\frac{\sum_{t\in V}\mathbf{1}(e_t\leq10\,\mathrm{m})}{N}.
$$

We add interpolated INS altitude and undulation and transform the ellipsoidal height to DHHN2016 with GCG2016. We compute east, north and height RMSE for the body origin. The 3D error is the vector norm at each valid query. We report its RMSE, maximum and 95th percentile. CEP50 and CEP95 are the empirical median and 95th percentile of horizontal distance from the reference. We linearly interpolate between ordered samples.

We apply the same success formula at 5, 10 and 25 m in both dimensions. Availability is the fraction of queries with an output. Missing estimates count as misses and are excluded from error statistics. Accuracy uses zero simulated service delay. All clips informed development.

<!-- page -->
## 5　Results

### 5.1　Comparison of feature and matching algorithms

We first compare five front ends in a common prior-free global search on LTC. This existing benchmark uses the winter shoreline, winter suburb and summer suburb clips. The reference tiles, DSM, minimum of 20 inliers and pose acceptance procedure are shared. Each implementation retains its own feature budget and image preprocessing, so the comparison concerns complete front ends. We score poses before filtering to keep inertial propagation from masking missing visual fixes.

**Table 3. Prior-free visual localization.** Each cell gives visual fixes / queries and, in parentheses, horizontal RMSE in metres on those fixes alone. A dash denotes no pose to score. Coverage and error must be interpreted together.

| Front end | Winter shore | Winter suburb | Summer suburb |
|---|---:|---:|---:|
| SIFT + ratio test | 0/32 (—) | 0/12 (—) | 0/12 (—) |
| XFeat | 0/32 (—) | 6/12 (10.70) | 0/12 (—) |
| DISK + LightGlue | 2/32 (4.90) | 9/12 (4.89) | 2/12 (31.81) |
| RaCo-ALIKED + mutual NN | 0/32 (—) | 0/12 (—) | 0/12 (—) |
| RaCo-ALIKED + LightGlue | 4/32 (5.32) | 12/12 (4.91) | 9/12 (19.29) |

On the shoreline, DISK with LightGlue had a lower RMSE on two fixes than the RaCo combination on four. The subsets may differ, so this observation cannot establish greater accuracy at identical times. In the winter suburb the two systems had similar errors, while the RaCo combination provided three additional poses. With RaCo-ALIKED features fixed, mutual nearest neighbours produced no poses and LightGlue yielded 25 across the three clips. We therefore retained this feature and matcher combination for the geometry and fusion experiments.

The summer suburb exposes another limitation. Two of the nine RaCo-ALIKED and LightGlue fixes had horizontal errors above 25 m. One of the two DISK fixes also exceeded 25 m. A geometrically accepted pose can still be geographically wrong. The closed-loop evaluation therefore includes success counts and peak error.

The prior-free experiment omits the proposed feedback policy. Subtracting the navigation RMSE of 3.10 m below from the visual RMSE of 5.32 m here would confound changes in the evaluated samples, the search and the estimator. Section 5.4 uses controlled switches to evaluate individual decisions.

<!-- page -->
### 5.2　Closed-loop performance across regions

All sites used the same models, geometric thresholds, crop policy and filter parameters. Startup frames are included. The sampled reference paths measure approximately 1290, 1127 and 1069 m for the shoreline, forest and suburb. Together they cover 3.49 km across two flight dates. Because the suburban flight also differs in season, this comparison describes the chosen regions without identifying a causal terrain effect.

**Table 4. Horizontal navigation errors by region.** Errors are in metres. The pooled row uses all 96 individual samples.

| Site | Outputs | RMSE | P95 | Peak | ≤5 m | ≤10 m |
|---|---:|---:|---:|---:|---:|---:|
| Shoreline | 32/32 | 3.10 | 5.07 | 7.49 | 29 | 32 |
| Forest | 32/32 | 5.36 | 11.01 | 13.83 | 24 | 29 |
| Suburb | 32/32 | 2.95 | 4.36 | 6.14 | 31 | 32 |
| Pooled | 96/96 | 3.96 | 6.75 | 13.83 | 84 | 93 |

![Horizontal errors at each query](ltc_position_errors.png)

**Figure 3a. Horizontal error over time.** Panels share the same vertical scale. The dashed line marks 10 m. Filled markers indicate an accepted pose update. Open markers include rejected, missing and partial updates, all with valid navigation outputs here. Times are relative to the first exposure.

The forest exceeds 10 m at 0, 1 and 4 s. The largest error in its remaining 27 queries is 6.50 m. Shoreline error peaks at 2 s. The last two shoreline estimates remain within 10 m without a new absolute pose. Propagation can bridge short gaps, but these observations do not measure drift over extended visual outages.

<!-- page -->
#### 5.2.1　Search behaviour and filter decisions

| Shore · Winter · 75900 | Forest · Winter · 110300 | Suburb · Autumn · 177200 |
|---|---|---|
| ![Shore · Winter · 75900](photos/2022-02-23-11-45-35_75900.png) | ![Forest · Winter · 110300](photos/2022-02-23-11-45-35_110300.png) | ![Suburb · Autumn · 177200](photos/2022-10-19-14-14-59_177200.png) |

**Figure 3b. Regional queries at 16 s.** The same flights as Figure 1, shown at a common time in camera orientation.

To identify where the system spends its search effort, we counted distinct pairs of a query rotation and a map window. Reusing the same pair within a query does not increase that count. The shifted crop adds one pair at the selected rotation. A query can produce multiple candidate poses but has one primary filter outcome.

**Table 5. Search and filter audit.** Shift and global fallback count queries. Pairs count combinations. The last four columns are mutually exclusive and sum to 32 per row.

| Region | Shift | Fallback | Pairs | Accepted | Rejected | No pose | Partial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shoreline | 32 | 15 | 992 | 24 | 3 | 5 | 0 |
| Forest | 26 | 8 | 1210 | 24 | 2 | 5 | 1 |
| Suburb | 7 | 4 | 743 | 29 | 2 | 1 | 0 |

**Shoreline.** The system added a crop to every query and entered global fallback 15 times. At 2 s the anchor homography inliers covered about 74% of the query but numbered only 41. A coverage-only rule would miss this trigger. The final error at this instant was also the largest on the shoreline. Triggering an extra match is insufficient evidence that the match helped.

**Forest.** The system shifted less often than on the shoreline but tested more pairs. The base search extent and the extra crop control different sources of work. The first forest query produced multiple candidates and the accepted update left a 13.83 m error. At 28 s the short window produced a partial correction, which we separate from an absolute pose.

**Suburb.** Only seven queries triggered an extra crop and 29 received an accepted pose. Distributed corners at junctions and buildings offer a possible explanation. Texture, flight height and viewpoint were not independently controlled.

#### 5.2.2　Sensitivity to the startup interval

We used the 4 s velocity-refit window to inspect the first five queries separately. RMSE over 0–4 s and the remaining 27 queries was 5.36 and 2.46 m on the shoreline, 10.39 and 3.75 m in forest, and 4.11 and 2.68 m in the suburb. This split localizes the largest errors. Removing startup from Table 4 would lower all three RMSEs and hide every forest exceedance.

<!-- page -->
### 5.3　Seasonal revisits within the same region

We hold both reference rasters fixed within each site. Forest has winter and summer flights. The suburban site has winter, autumn and summer flights. We have one eligible shoreline clip and draw no seasonal conclusion for water. All windows contain 12 queries. We do not pool observations from different regions that happen to share a season.

**Table 6. Horizontal errors on repeat flights.** All errors are in metres. Each row uses 12 queries. Where no position is available, the navigation error is undefined.

| Site | Season | Outputs | RMSE | Peak | ≤10 m | Path (m) |
|---|---|---:|---:|---:|---:|---:|
| Forest | Winter | 12/12 | 7.46 | 13.83 | 9/12 | 394.6 |
| Forest | Summer | 9/12 | 30.25 | 40.08 | 0/12 | 470.6 |
| Suburb | Winter | 12/12 | 2.86 | 6.20 | 12/12 | 451.4 |
| Suburb | Autumn | 12/12 | 3.12 | 6.14 | 12/12 | 377.2 |
| Suburb | Summer | 12/12 | 14.67 | 27.66 | 5/12 | 516.6 |

| Forest · Winter · 109900 | Forest · Summer · 167950 |
|---|---|
| ![Forest · Winter · 109900](photos/2022-02-23-11-45-35_109900.png) | ![Forest · Summer · 167950](photos/2022-06-10-10-42-22_167950.png) |

| Suburb · Winter · 164450 | Suburb · Autumn · 176950 | Suburb · Summer · 216100 |
|---|---|---|
| ![Suburb · Winter · 164450](photos/2024-01-29-12-31-01_164450.png) | ![Suburb · Autumn · 176950](photos/2022-10-19-14-14-59_176950.png) | ![Suburb · Summer · 216100](photos/2022-06-14-10-16-48_216100.png) |

**Figure 4. Same-site seasonal photographs.** Forest above, suburb below. We selected one frame per season to maximize the minimum pairwise footprint overlap, yielding 88.8% and 57.5% respectively. Errors played no role in selection.

We rasterized the union of the 12 quadrilaterals for each clip on a 1 m grid. Intersection over union was 79.0% for the forest winter–summer pair. Suburban coverage overlapped by 83.7% for winter–autumn, 57.7% for winter–summer and 57.9% for autumn–summer. Shared ground area cannot establish that the same canopy or facade was visible.

Summer forest initialized from four frames at 3 s with 24.54 m error. No new absolute pose followed over the final eight queries. Error reached 40.08 m despite substantial winter–summer overlap. In the suburb, less than 60% of the combined area was shared in either comparison involving summer. The summer flight also covered a longer distance in 11 s. Season, visibility and motion therefore remain intertwined.

<!-- page -->
#### 5.3.1　Consecutive accepted errors in the summer suburb

All three suburban flights yielded a navigation position at every query. All 24 winter and autumn estimates were within 10 m, compared with five in summer. The filter accepted all 12 summer pose updates. The principal risk here is a stream of plausible positions with substantial error. Figure 5 compares body positions derived from the selected visual poses using the extrinsics with the fused output.

![Visual and navigation error in summer](ltc_summer_suburb.png)

**Figure 5. Summer suburban errors.** Dashed orange shows the visual pose before fusion, solid green the navigation output, and the dotted line the 10 m threshold. Both use the same body reference and timestamps. These poses use closed-loop priors, unlike the prior-free benchmark in Table 3.

**Table 7. Last four summer queries.** Inliers and median residuals describe the visual pose returned for that query. A different candidate might have had the highest inlier count during search.

| Time (s) | Frame | Inliers | Median (px) | Visual (m) | Navigation (m) |
|---:|---:|---:|---:|---:|---:|
| 8 | 216100 | 31 | 4.77 | 17.59 | 14.22 |
| 9 | 216150 | 44 | 4.57 | 51.09 | 18.35 |
| 10 | 216200 | 45 | 4.02 | 51.84 | 24.98 |
| 11 | 216250 | 32 | 5.35 | 22.10 | 27.66 |

At 9 and 10 s, both candidates passed prior and multi-tile checks with more than twice the minimum inlier count. Both visual errors exceeded 50 m. At 11 s the visual error fell while the navigation error continued to increase. This pattern is consistent with persistence of earlier errors in the state. The logs cannot identify whether a repetitive landmark, a map change or a drifting prior initiated the failure.

All 12 winter poses followed the strict path. Four summer poses followed it and eight used weak-candidate recovery. The groups differ in scene content and geometry, so these counts alone cannot predict the net effect of disabling recovery. The frame indices identify a concrete case for testing correlated evidence and persistent bias.

<!-- page -->
### 5.4　Single-module ablations

Each experiment changes one switch for the 96 regional queries and restarts the full search, pose solver and filter. Images, timestamps, maps, reference trajectories, calibration and model weights are fixed. Identical features and image-pair matches may be reused. Each run generates its own priors. All five conditions returned 96 positions. Each contrast includes the response of the entire feedback loop, so individual differences cannot be added together.

**Table 8. Module ablations.** Site columns give horizontal RMSE / peak error (m). Pooled RMSE (m), successes and match pairs span all three clips.

| Condition | Shoreline | Forest | Suburb | Pooled | ≤10 m | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| Proposed method | 3.10 / 7.49 | 5.36 / 13.83 | 2.95 / 6.14 | 3.96 | 93 | 2945 |
| No shift | 4.57 / 10.05 | 5.55 / 13.83 | 2.92 / 6.14 | 4.48 | 91 | 2832 |
| No joint PnP | 4.85 / 7.74 | 5.24 / 13.83 | 2.87 / 6.14 | 4.44 | 94 | 2929 |
| No pose information | 18.20 / 49.59 | 10.02 / 24.53 | 6.24 / 16.18 | 12.52 | 70 | 2916 |
| No heading priority | 3.10 / 7.49 | 5.32 / 13.83 | 2.90 / 6.14 | 3.93 | 93 | 4215 |

**Tile shift.** We suppressed only the additional crop, retaining local search, expansion and candidate selection. Enabling it reduced shoreline RMSE by 32.2% and the peak from 10.05 to 7.49 m. Across sites it required 113 additional pairs. Suburban RMSE rose slightly. The shift benefit was concentrated on water.

**Joint PnP.** Single tiles remained eligible to produce poses. Joint solving improved shoreline RMSE, but forest successes fell from 30 to 29 and suburban RMSE increased slightly. Correspondences may share errors. This contrast tests the entire joint path and cannot separate gain screening from re-estimation.

**Pose information.** Without the six-dimensional information update, the filter still scales a base pose covariance by observation quality. Front-end geometric screening stays active. Pooled RMSE rose from 3.96 to 12.52 m, the largest change tested. This includes the indirect effect of altered priors on later searches.

**Heading priority.** The control tests all orientations together during global fallback while keeping local search unchanged. Heading priority saved 1270 pairs (30.1%) and raised pooled RMSE by about 0.03 m. The success count and overall peak were unchanged. The evidence supports a reduction in matching work.

<!-- page -->

### 5.5　Three-dimensional navigation and horizontal error coverage

All errors are in metres. E, N, U and 3D denote the east, north, height and spatial RMSE. P95 and Max refer to spatial distance. CEP50 and CEP95 are the empirical horizontal radii. Hits count spatial errors within 5, 10 and 25 m in that order. W, S and A denote winter, summer and autumn.

**Table 9a. Regional clips.** Each has 32 queries. The pooled row uses all 96 observations.

| Clip | E / N / U | 3D | P95 / Max | CEP50 / 95 | Hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Water W | 2.58 / 1.72 / 1.24 | 3.33 | 5.18 / 7.49 | 2.36 / 5.07 | 29 / 32 / 32 |
| Forest W | 4.25 / 3.27 / 1.76 | 5.64 | 11.11 / 14.24 | 3.38 / 11.01 | 21 / 29 / 32 |
| Suburb A | 2.44 / 1.66 / 1.11 | 3.15 | 5.13 / 6.24 | 2.58 / 4.36 | 30 / 32 / 32 |
| Pooled | 3.19 / 2.34 / 1.40 | 4.20 | 7.50 / 14.24 | 2.71 / 6.75 | 80 / 93 / 96 |

**Table 9b. Within-site revisits.** Each has 12 queries, including the initial windows of the winter forest and autumn suburban clips.

| Clip | E / N / U | 3D | P95 / Max | CEP50 / 95 | Hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest W | 6.61 / 3.45 / 2.64 | 7.91 | 12.57 / 14.24 | 4.76 / 12.30 | 4 / 9 / 12 |
| Forest S | 4.64 / 29.89 / 1.69 | 30.30 | 38.68 / 40.16 | 27.99 / 38.60 | 0 / 0 / 2 |
| Suburb W | 2.58 / 1.24 / 0.65 | 2.93 | 5.86 / 6.27 | 1.68 / 5.79 | 10 / 12 / 12 |
| Suburb A | 2.34 / 2.07 / 1.49 | 3.46 | 6.10 / 6.24 | 2.34 / 5.32 | 10 / 12 / 12 |
| Suburb S | 12.76 / 7.25 / 4.64 | 15.39 | 26.32 / 27.89 | 10.74 / 26.19 | 1 / 3 / 10 |

**Table 9c. Spatial success and distance without GNSS updates.** Path sums horizontal reference steps between queries. Valid denotes the longest run with outputs at both ends of every step. Missing estimates count as misses at all three thresholds.

| Clip | 5 m | 10 m | 25 m | Avail. | Path / valid (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Water W 31 s | 90.6% | 100% | 100% | 100% | 1289.7 / 1289.7 |
| Forest W 31 s | 65.6% | 90.6% | 100% | 100% | 1127.2 / 1127.2 |
| Suburb A 31 s | 93.8% | 100% | 100% | 100% | 1068.6 / 1068.6 |
| Forest W 11 s | 33.3% | 75% | 100% | 100% | 394.6 / 394.6 |
| Forest S 11 s | 0% | 0% | 16.7% | 75% | 470.6 / 344.0 |
| Suburb W 11 s | 83.3% | 100% | 100% | 100% | 451.4 / 451.4 |
| Suburb A 11 s | 83.3% | 100% | 100% | 100% | 377.2 / 377.2 |
| Suburb S 11 s | 8.3% | 25% | 83.3% | 100% | 516.6 / 516.6 |

The three independent starts span 3485.5 m in total. The longest single run spans 1289.7 m. Pooled spatial success is 83.3%, 96.9% and 100%, compared with 87.5%, 96.9% and 100% in the horizontal plane. Height errors reduce the summer suburban count within 10 m from five to three. In the summer forest the first three queries have no output and all nine estimates exceed 10 m.

<!-- page -->
## 6　Discussion

### 6.1　Observability and correctness

A horizontal error ellipse answers a conditional question. Given the current correspondences, how sensitive is reprojection to perturbations of horizontal position? An entire group of matches on repetitive roofs or trees can be displaced coherently. The ellipse around that wrong solution may still be small. Multiple tiles may also reuse the same misleading texture. The two consecutive summer errors show that agreement with a prior, support across tiles and ample inliers can coexist at the wrong geographic location.

A testable extension would measure how many independent landmarks the shifted crop adds outside the anchor support and monitor the direction of successive innovations. Persistent innovations in one direction could trigger downweighting or reinitialization. Such a rule must be evaluated on independent flights with the cost of rejecting correct poses included. The present data do not support a new threshold.

### 6.2　Limits on generalization and computation

The three development trajectories and the revisit windows share scenery, filter states within flights and sometimes identical frames. Queries are correlated. A few regions cannot represent all terrain. We selected the shift fraction, trigger thresholds, heading threshold and velocity constraints with access to development data. The resulting accuracy does not estimate performance in unseen regions. A follow-up evaluation should group all seasonal flights at one site into the same geographic holdout and use the flight segment as the statistical unit.

On the same set of valid outputs, squared 3D RMSE is the sum of the three axis mean square errors. Height contributes only 0.31% of that sum in summer forest. In the summer suburb, frame 215950 has a horizontal error of 9.09 m and a height error of 7.42 m. Its 3D error of 11.73 m exceeds the 10 m threshold.

### 6.3　Computational performance

We timed a single CPU thread on an Intel Core i7-1255U after model warm-up and map preparation. Persistent query-feature and match caches were disabled. Serial throughput divides valid positions by total frame processing time through filter output, including failed attempts. Winter shoreline throughput was 0.0214 valid outputs/s. The mean was 46.80 s and P95 was 142.20 s. All 32 frames exceeded 1 s. The 1 Hz query schedule does not establish onboard delivery rate. Timing excludes communication and queues. The accompanying summary identifies the clips with complete timing.

## 7　Conclusions

We evaluated map-window selection, cross-tile geometric verification and inertial fusion in a common closed loop. All 32 shoreline estimates stayed within 10 m, while forest exceedances clustered at startup. The summer suburban revisit shows that complete output coverage can coexist with persistent position error. The limiting questions are whether stable features remain visible, whether their geometry adds complementary directional constraints, and whether genuinely independent observations can correct a biased prior. Consecutive accepted errors and recovery after loss of absolute positioning warrant further evaluation.

<!-- page -->
## References

1. Kinnari, J., Renzulli, R., Verdoja, F., Kyrki, V. [LSVL: Large-scale season-invariant visual localization for UAVs](https://arxiv.org/abs/2212.03581). arXiv:2212.03581, 2022.

2. Sarlin, P.-E., Cadena, C., Siegwart, R., Dymczyk, M. [From Coarse to Fine: Robust Hierarchical Localization at Large Scale](https://arxiv.org/abs/1812.03506). CVPR, 2019.

3. Schleiss, M., Hölzemann, H., Rouatbi, F., Fiolka, T., Pany, T., Förstner, R., Cremers, D. [Leaving the City: A Large-Scale Aerial Dataset for Cross-Season Localization in Unstructured Environments](https://hlzmnhnry.github.io/publications/ltc). ECCV, 96–113, 2026. [LTC data](https://ltc.cvg.cit.tum.de/).

4. Lowe, D. G. [Distinctive Image Features from Scale-Invariant Keypoints](https://doi.org/10.1023/B:VISI.0000029664.99615.94). International Journal of Computer Vision, 60, 91–110, 2004.

5. Tyszkiewicz, M. J., Fua, P., Trulls, E. [DISK: Learning Local Features with Policy Gradient](https://arxiv.org/abs/2006.13566). NeurIPS, 2020.

6. Potje, G., Cadar, F., Araujo, A., Martins, R., Nascimento, E. R. [XFeat: Accelerated Features for Lightweight Image Matching](https://arxiv.org/abs/2404.19174). CVPR, 2024.

7. Zhao, X., Wu, X., Chen, W., Chen, P. C. Y., Xu, Q., Li, Z. [ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation](https://arxiv.org/abs/2304.03608). IEEE Transactions on Instrumentation and Measurement, 72, 2023.

8. Shenoi, A., Lindenberger, P., Sarlin, P.-E., Pollefeys, M. [RaCo: Ranking and Covariance for Practical Learned Keypoints](https://arxiv.org/abs/2602.15755). arXiv:2602.15755, 2026.

9. Lindenberger, P., Sarlin, P.-E., Pollefeys, M. [LightGlue: Local Feature Matching at Light Speed](https://arxiv.org/abs/2306.13643). ICCV, 2023.

10. Wang, T.-C., Tsou, L.-H., Jhan, J.-P., Tang, R.-S. [UAV Visual Localization in GNSS-Denied Environments](https://doi.org/10.5194/isprs-archives-XLIX-B1-2026-55-2026). ISPRS Archives, XLIX-B1-2026, 55–61, 2026.

11. Vakhitov, A., Ferraz Colomina, L., Agudo, A., Moreno-Noguer, F. [Uncertainty-Aware Camera Pose Estimation from Points and Lines](https://arxiv.org/abs/2107.03890). CVPR, 2021.

12. Solà, J. [Quaternion Kinematics for the Error-State Kalman Filter](https://arxiv.org/abs/1711.02508). arXiv:1711.02508, 2017.

13. Fischler, M. A., Bolles, R. C. [Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography](https://doi.org/10.1145/358669.358692). Communications of the ACM, 24, 381–395, 1981.

14. Geobasis NRW. [Historische Digitale Orthophotos](https://www.opengeodata.nrw.de/produkte/geobasis/lusat/hist/hist_dop/) (2023) and [Bildbasiertes Digitales Oberflächenmodell](https://www.opengeodata.nrw.de/produkte/geobasis/hm/bdom50_las/) (2025). Datenlizenz Deutschland – Zero – Version 2.0.

15. Hölzemann, H., Schleiss, M. [SCAR: Satellite Imagery-Based Calibration for Aerial Recordings](https://arxiv.org/abs/2602.16349). arXiv:2602.16349, 2026.

16. ETH Zürich, ASL. [Kalibr IMU Noise Model](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model). Continuous-time noise densities and bias random walks.

**Data attribution.** LTC © 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V., Fraunhofer FKIE, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images reproduced in full, scaled for layout. CLC5-2018 © GeoBasis-DE / BKG (2025), [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0), rasterized by LTC. Map crops from Geobasis NRW [14].
