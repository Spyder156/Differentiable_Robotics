# Do the visual encoder and the destination carry useful information?

## Controller

The base is the existing language-conditioned DINO feedback controller, tok7_lang_fixed10. Its planner chooses a destination every ten frames. Its decoder receives a fresh observation every frame. In the destination interventions, the planner and the history it records are unchanged. Only the displacement supplied to the executor changes. Zero means stay at the chunk's starting point in embedding space. Previous means apply the preceding chunk's predicted displacement from the current chunk's starting point.

The trainable extension has two parts. A zero-initialized residual corrects each predicted destination using the current mixed observation and the original planner output. A head uses the current observation, corrected destination, and immediate decoded command to predict the next nine commands as residuals. Training uses 320 demonstrations, predicted token histories, complete chunks with a full forecast target, 1,000 AdamW updates and one seed. Encoder, mixer, original planner and feedback decoder weights stay fixed. The first command is the corrected feedback decoder's output. During deployment the planner still runs once per ten frames. Forecasts can cross a token boundary. In blending mode commands for the same execution time are averaged across the ten most recent forecasts with exponential weights that mildly favor older predictions. This tests ACT-style temporal ensembling on our model. It does not reproduce ACT's CVAE training or its architecture.

Offline on validation demonstrations, the immediate normalized action error changed from 0.3189 to 0.3162 with the correction. On unseen LIBERO-10 episodes it changed from 0.8330 to 0.8282. At the tenth frame of a chunk, when ten predictions were available, blending increased the validation error from 0.3160 to 0.3287 and the unseen error from 0.8380 to 0.8458. Rollouts test the actual effect on control.

## Vision

The existing policy attempts grasps in Spatial, Object and Goal. For the first sampled simulator state in an episode with confirmed finger contacts and at least 2.5 cm of object lift, we render the original scene and return only that object's free joint to its reset pose for a second render. The robot pose, fingers, other objects and camera stay fixed. We then restore the original joint before stepping physics. The additional collection includes a third render after a five-millimeter horizontal displacement. These are controlled visual counterfactuals, not videos of naturally failed grasps. This design tests object configuration, not contact understanding independent of object position.

Each encoder embeds the same resized images in single-frame mode. A separate nuisance test translates the entire 224-pixel image one pixel right and down using replicated edges. Euclidean distances are compared within the same encoder and pair. A linear ridge classifier is trained to label held versus returned-to-table images, keeping entire tasks out of training. A second split holds out entire object identities. The balanced accuracy is the average fraction correct across both classes. Paired ranking instead asks whether a held image receives a higher score than its exact counterfactual. PCA and ridge fits use training folds only. This is a small pooled probe across tasks from the training suites; the object-held-out split pertains to probe fitting, not pretraining the encoders.

## Representation results

There were 54 confirmed grasp poses from 22 tasks. Thirty-three involved the same black bowl. Thirty-eight poses also have the five-millimeter intervention. Large-change sensitivity is the median ratio of held-to-table embedding distance to the one-pixel image-shift distance. Fine-change sensitivity substitutes the five-millimeter displacement in the numerator.

| Measure | DINO | INERTIA v1c |
|---|---:|---:|
| Large change / image shift | 0.76 | 4.50 |
| Five-millimeter change / image shift | 0.37 | 0.46 |
| Five-millimeter change exceeds shift | 0/38 | 3/38 |
| Held-out-task balanced accuracy with all features | 63.9% | 51.9% |
| Held-out-task paired ranking | 94.4% | 85.2% |
| Held-out-object balanced accuracy | 56.5% | 50.0% |
| Held-out-object paired ranking | 87.0% | 66.7% |
| Held-out-task accuracy using only the top three components | 52.8% | 50.0% |

INERTIA makes the gross object change large relative to camera jitter. A task-independent threshold on the linear probe still struggles to identify the held state. The full INERTIA vector ranks paired grasp states better than chance, so the evidence does not support complete loss of object information. On the task-held-out folds only 6.4% of the median squared held-to-empty difference lay in INERTIA's top three components. Low global dimensionality and the directions that carry subtle state differences are distinct questions.

## Closed-loop results

On the first 30 starts, the unmodified controller reproduced 18 successes. Zero displacement yielded 2 successes, losing 16 previously successful starts and gaining none. Using the previous move at the current pose yielded 13, losing seven starts and gaining two. The wrong-move result was task dependent: Spatial dropped from 8/10 to 3/10, Object rose from 6/10 to 7/10, and Goal dropped from 4/10 to 3/10. The destination affects control even with current visual feedback. Zeroing it is a stronger distribution shift than reusing the previous prediction.

| Forecast execution | Starts 0–1 | Starts 2–3 | Total |
|---|---:|---:|---:|
| Original fixed-10 reference | 18/30 | 19/30 | 37/60 |
| Corrected destination, freshest command | 20/30 | 21/30 | 41/60 |
| Identical corrected weights, blended commands | 17/30 | 15/30 | 32/60 |

For blending versus freshest, five paired starts changed to success and fourteen changed to failure. All methods used roughly ten high-level decisions per 100 executed frames. The second cohort uses disjoint starts for the same 15 tasks. A single head-training seed was tested. The 41 versus 37 difference is preliminary. Adaptive boundary timing and joint pixel-to-control training were outside this fixed-clock milestone.

The next adaptive-timing test can use the corrected fresh-command controller as a competent anchor. Preserve a fixed-clock control and give the causal mixer credit for candidate cut costs. For joint encoder training, keep both the matched-pose object-state readout and the five-millimeter-to-shift comparison as evaluation targets; raw smoothness or retained variance alone cannot measure them.
