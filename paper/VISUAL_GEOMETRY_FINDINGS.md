# Visual motion geometry and action timing

We want a robot to represent an ongoing task as a path. The camera encodes what moved. A causal mixer adds the goal, robot state, gripper and recent commands. A turn in the mixed path could then tell the robot when another motor decision is worth making. These experiments separate two questions. Does the visual path help control the robot? Does reading a turn in the mixed path transfer better than learning a direct replanning decision?

## The camera improved closed-loop reaching

The robot received a goal image and issued four planar commands with its gripper open. The generic DINO and original INERTIA cameras each fitted the same control rule to the same source motion examples. The controller received a fresh exterior image after every command. The registered confirmation included two goals on one fresh start for each of the remaining 78 LIBERO-90 task definitions. These span 65 distinct instruction texts and 20 physical scene setups.

| Frozen camera | Mean final hand error | Goals within 10 mm |
| --- | ---: | ---: |
| DINO | 30.73 mm | 28/156 |
| Original INERTIA | 18.52 mm | 80/156 |

The paired mean improvement was 12.21 mm, with a 95% task-bootstrap interval of 6.52 to 17.82 mm. The effect retained its direction when grouped by scene and by instruction. INERTIA also had the largest single miss, 167 mm. These outcomes measure image-goal reaching in simulation. A full language-instructed placement has additional perception and control requirements. [Confirmation protocol](../encoder/dec28_straight/confirm_reach_protocol.py) · [Independent verification](../encoder/dec28_straight/verify_confirm_reach.py)

Two frozen-feature probes illustrate that distinction. Across eight held-out task contexts, a readout identified the delivered mug with 100% accuracy on INERTIA and 93.8% on DINO. A different readout classified physical movements and camera jitter at 61.7% on INERTIA and 88.3% on DINO. The reaching advantage coexists with a weakness in distinguishing some observed changes. [Probe outcomes and aggregation](../encoder/dec28_straight/summarize.py)

## What a visual turn represented

Every goal-generating reference issued command A twice, then command B twice. All cameras saw the same five images. The table compares the average angle between eight-control movements while the command repeated and when it changed. The physical row uses the simulator’s hand coordinates. Both camera rows use the 544 coordinates seen by their controllers.

| Measured path | Repeat the command | Change the command |
| --- | ---: | ---: |
| Physical hand | 20.5° | 54.9° |
| DINO | 95.1° | 101.8° |
| Original INERTIA | 32.8° | 61.5° |

INERTIA increased the separation between these two cases by 22.0° relative to DINO (95% paired task interval 17.9° to 26.2°). This descriptive analysis measures sensitivity to a physical change of command. Whether a task requires replanning is a separate question. [Camera measurements](../encoder/dec28_straight/paired_camera_bends.py) · [Physical comparison](../encoder/dec28_straight/paired_camera_contrast.py)

## Isolating the extra straightening loss

Original INERTIA fine-tunes the DINO backbone on robot images with several losses. A separate experiment held the camera architecture and source training constant. Both compact spatial encoders predicted future observations and had the same appearance and covariance constraints. One also penalized turns in its frame-local visual features, before context mixing. After the original reaching confirmation, we froze the two controllers and assigned each of three paired training seeds 26 of the 78 task IDs.

On the same 156 goals, prediction alone averaged **25.76 mm**, and adding straightening averaged **25.36 mm**. The paired difference was −0.40 mm (95% task interval −2.34 to +1.54 mm). The two cameras reached within 10 mm on 31 and 39 goals. Each of the 156 repeated DINO action, camera and position traces matched its earlier rollout exactly. The added loss changed the full-space repeat-versus-switch angle separation by 0.21° (95% task interval −0.06° to +0.47°). [Matched controllers](../encoder/dec28_straight/paired_camera_reach.py) · [Study verification](../encoder/dec28_straight/paired_camera_results.py)

Before reading the new camera scores, we also fixed a comparison that executes **every fit seed on every goal**. Across 936 learned-controller rollouts, prediction alone averaged **25.89 mm** and adding straightening averaged **25.85 mm**. The paired difference was −0.04 mm (95% task interval −1.11 to +1.00 mm). Straightening changed the issued sequence on 388/468 pairs. It reached the secondary 10 mm threshold on 103/468 versus 88/468, a difference of +3.2 percentage points (interval −0.2 to +6.6). The 468 comparisons reuse 156 goals across three fits. Against DINO, the prediction-only recipe reduced mean error by 4.85 mm (interval 1.58 to 8.27 mm). Original INERTIA reduced it by a further 7.37 mm relative to prediction alone (2.08 to 12.48 mm). [All-seed verification and aggregation](../encoder/dec28_straight/paired_camera_cross_results.py)

## What training the boundary achieved

A causal mixer received current and previous camera features, the image goal, robot and gripper state, and the issued command. We executed all four allowed early/late schedules from each training start. Their measured terminal errors supplied credit to the mixer. The geometric reader scored a signed turn, and the direct reader scored the latest mixed state. Both received four motor calls.

On the first 132 held-out goals both learned readers averaged 19.5 mm. On an independent 72-goal timing panel, after expanding training to 252 source requests and estimating the cost of each decision, the geometric reader averaged **21.01 mm**, the direct reader **20.89 mm**, and fixed timing **20.77 mm**. The geometric-minus-direct difference was +0.12 mm (95% task interval −0.89 to +1.06 mm). The learned readers chose different schedules on 45 requests and issued different physical commands on 36. Hindsight over the four schedules reached 17.79 mm. [Outcome training](../sim/dec28_timing_values/values.py) · [Command verification](../sim/dec28_timing_values/decision_audit.py)

## Relation to prior work

Temporal Straightening aligns neighboring visual displacements to improve latent planning. We applied its extra loss before the contextual mixer. GeoAAC chooses an execution horizon using the internal denoising path of one proposed action sequence. Our proposed clock observes how the robot’s interpretation changes after commands have been executed. On our 88-start π0.5 panel, published GeoAAC solved 45 and fixed-eight solved 46. A budget-constrained variant solved 50. Its paired difference from fixed-eight spanned −3.4 to +12.5 percentage points. [Temporal Straightening for Latent Planning](https://arxiv.org/html/2603.12231v1) · [GeoAAC](https://arxiv.org/html/2609.20776v1)

## Next decision

The camera result supports an internal research proposal. To establish the action-token claim, train a shared motor that can recover as well as continue, then test on withheld contact-rich tasks where those alternatives can lead to different placement outcomes. Give fixed, direct and geometric timing the same motor and call budget. The most informative trials will include identical observed grasps paired with different requested objects.

The signed turn is computed from observations the direct reader also receives. Its scientific advantage would be an inductive bias that transfers to new situations or learns from fewer source tasks. Varying the number of source task families while holding the destination tasks fixed would test that claim directly.
