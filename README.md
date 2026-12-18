# Rectangular Metamaterial Plate Model



The idea is to compare how changes to the honeycomb core geometry and
sandwich dimensions affect:

* areal mass;
* natural frequencies;
* centre deflection under a simple uniform pressure;
* dynamic response under an optional subsonic airflow condition.



## Important modelling notes

* The core properties use the equivalent-property equations in the original
`honeycomb.py` approach. They are not a substitute for validating a
detailed unit-cell model or physical specimen.
* The plate solver uses a truncated basis expansion. Check convergence by
increasing `order`; a result that changes substantially with order is
not ready to report.
* The optional airflow model is a low-speed potential-flow approximation
and is restricted to Mach number below 0.3.
* A damping-ratio zero crossing is reported only if the calculated modal
damping changes from positive to negative within the selected speed range.
This is an estimated model boundary, not automatically a validated flutter
speed.
* The current model does not yet include calibrated pressure-dependent
metamaterial stiffness, snap-through, hysteresis or active control. Those
need measured or separately validated constitutive relationships before
being added.

## 

