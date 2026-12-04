# SRN intervention catalogue v1

This is a broad, non-exhaustive map of possible interventions, not a recommended solution, parameter recipe, ranked search order, mandatory sweep or permission allowlist. Entries may interact and several can affect the same computational property. Diagnose the property, predict observable consequences, then select a discriminating intervention. A null result at one setting does not exclude an entire mechanism. Use matched seeds, controls and exposure; inspect unsuccessful settings.

## Model parameters and initial conditions, within the chosen SRN class

- Hidden width / capacity and input or output dimensionality compatible with fixed observations and targets.
- Input, recurrent and output weight initialization distributions, variances/scales, relative scales and correlations.
- Dense random, orthogonal or structured initialization; recurrent matrix gain, singular spectrum, eigenstructure and sparsity. Spectral radius alone does not characterize driven nonlinear dynamics.
- Bias initialization and trainability; initial hidden states and reproducible state initialization.
- Context input strength, duration and timing; symbol/input strength, normalization and embeddings; additive versus context-modulated input representations, with identical behavioral information and targets.
- Which existing parameter groups are trained or frozen; layer-specific update rates and learning schedules.
These are candidates, not claims that every change has demonstrated a desired effect in this task.

## Training and optimization

- Step size, schedules, momentum, adaptive versus ordinary gradient optimization; parameter-group learning rates.
- Gradient clipping, gradient noise and numerical precision, with stability/accuracy diagnostics.
- Full versus truncated backpropagation horizons, detach boundaries, batch size and gradient accumulation.
- State carry/reset rules, washout and sequence boundaries, subject to the fixed human-task protocol.
- Exposure count, repetition, order, interleaving versus blocking, spacing and curriculum; primary human tests keep their fixed schedule.
- Loss formulation, auxiliary predictive/representation objectives and relative weights, while preserving the unchanged behavioral evaluator and targets.
- Weight decay, regularization, parameter constraints and stochastic corruption with recorded train/test differences.
- Teacher forcing versus autonomous rollout where task-compatible; disclose when they answer different behavioral questions.

## Pretraining and developmental history

- No pretraining versus explicit pretraining; report its data, labels, updates, CPU and provenance.
- Sequence complexity, lengths, diversity and exposure frequency; gradual versus fixed difficulty.
- Predictive, reconstruction or auxiliary tasks using permitted data, followed by task training; freezing versus finetuning.
- Experience with context cues, common structure or context changes, without supplying the target test answers.
- Relative training of input/recurrent/output maps; compare histories with matched total exposure and suitable no-pretraining controls.
Pretraining must not introduce withheld evaluation cases or alter the fixed primary test protocol.

## Departures from a fixed vanilla SRN: label separately

Activation-function changes, leaky units, normalization layers, recurrent noise mechanisms, architectural depth, skip connections, modular pathways, gated cells, separate experts and plasticity rules can be investigated in a broader study. They may change the model class. An LSTM/GRU result is not a vanilla-SRN replication. Do not silently mix these with the primary minimal-model comparison. The same scientific scope applies in both arms; the catalogue grants no extra permission.

## Measurements connecting levers to mechanisms

Check activation ranges/saturation, hidden-state timescales and sensitivity, perturbation recovery, gradient magnitudes and alignment, representational overlap, loss headroom, and transfer. These are diagnostics, not behavioral acceptance criteria. A change in a diagnostic without the target behavior is not success; behavior alone does not identify a unique internal mechanism.

## Starting references and scope

- Elman (1990), Finding Structure in Time: shared recurrent hidden-state prediction. https://doi.org/10.1207/s15516709cog1402_1
- Elman (1993), Learning and development in neural networks: the importance of starting small: developmental/curriculum manipulations. https://doi.org/10.1016/0010-0277(93)90058-4
- Sutskever et al. (2013), On the importance of initialization and momentum in deep learning: initialization and optimization in deep/recurrent models. https://proceedings.mlr.press/v28/sutskever13.html
- Pascanu et al. (2013), On the difficulty of training recurrent neural networks: gradient instability, clipping and optimization. https://proceedings.mlr.press/v28/pascanu13.html
- Le et al. (2015), A Simple Way to Initialize Recurrent Networks of Rectified Linear Units: initialization jointly with a changed activation class; not direct evidence about tanh SRNs. https://arxiv.org/abs/1504.00941
- Saxe et al. (2014), Exact solutions to the nonlinear dynamics of learning in deep linear neural networks: conceptual connection between initial conditions and learning dynamics in a different model class, not a theorem about nonlinear SRNs. https://arxiv.org/abs/1312.6120

This is a curated synthesis, not a systematic review of every published manipulation. Citations support their named topics, not every proposed item. No original target-paper model recipe or earlier lab outcomes are provided here.
