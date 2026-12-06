# Nuisance parameters, power and priors

## Nuisance parameters

Often a simulator has parameters ν that matter to the data but not to the question. A
confidence set for θ alone must cover θ whatever ν is. With `nuisance="max"`, the
default, fabulous calibrates on (θ, ν) and takes, at each θ, the largest critical value
over a grid of ν: the set accepts θ if some ν makes the data plausible. This keeps local
validity in (θ, ν), up to the calibration's error and the grid's resolution, at the cost
of larger sets. `nuisance="average"` calibrates on θ alone, averaging over the
proposal's ν. It is cheaper, but valid at θ only on average over ν, and at a fixed ν its
coverage can be far below the nominal level.

## Power

Among valid methods, the better one gives smaller sets. `fab.power` estimates the
expected volume of a method's sets at each θ, V(θ) = E[vol R(X) ∣ θ], from held-out
simulations. By Pratt's identity this volume is the integral over θ′ of the probability
that the set covers a wrong value θ′, so a smaller volume means fewer false values
accepted. The statistic sets the power; the calibration sets the validity.

(priors-and-proposals)=
## Priors and proposals

Two distributions over θ appear, and neither decides validity:

- The **proposal** r(θ) draws the calibration parameters. It affects how accurate the calibration is where it puts few points, so it should cover every θ where sets are built, with some margin.
- A **prior** π(θ), if the statistic uses one, shapes the statistic and so the power.

Because calibration holds at each θ, the sets stay valid when the true parameters are
distributed differently from the prior, or chosen by nature rather than drawn at all.
This is where fabulous parts from credible regions, whose average coverage holds only
under the prior they assume.
