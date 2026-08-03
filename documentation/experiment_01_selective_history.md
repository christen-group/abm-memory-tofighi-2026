# Experiment 1: Selective Historical Access

## Idea and theoretical basis

The baseline firm implementation reconstructs the complete capital-purchase
history as a three-dimensional NumPy array during every simulation month.

The resulting array has the dimensions:

`simulation periods × firms × industries`

However, the capital-stock calculation only uses one delayed historical value
for each firm-industry combination.

The experiment tests whether directly accessing the required historical
periods can reduce unnecessary array materialisation and runtime.

## Observed baseline behaviour

```python
complete_purchase_history = np.array(
    self.ts.historic("capital_purchases")[1:]
)
```
The size of this temporary array grows with simulation duration, although the
number of values required for the current calculation does not.

## Hypothesis

Selective access should:

preserve all model outputs;
reduce temporary data materialisation;
improve runtime;
make capital-stock calculation time less dependent on total history length;
leave retained history memory unchanged.

The final point is important: this experiment changes how history is accessed,
not how much history is stored.

## Implemented changes

A new SelectiveHistoryFirms class inherits from the baseline Firms class
and overrides only compute_capital_stock().

The implementation directly accesses the required monthly arrays from the
existing history list.

```python
required_period = purchase_history[-delay - 1]

delayed_purchases[:, industry] = (
    required_period[:, industry]
)
```
The baseline implementation remains unchanged.

## Correctness validation

The baseline and experimental models use:

identical configurations;
identical deterministic initial conditions;
identical monthly inputs;
identical economic equations.

Complete output arrays are compared using numpy.testing.assert_allclose.

## Experimental setup

To be completed after benchmark design.

## Results

To be completed after measurements.

## Interpretation and limitations

To be completed after measurements.

## Conclusion

To be completed after measurements.