# External Material Provider C ABI

The `MaterialCAPI` defines a versioned C ABI for synchronous, batch-based material property evaluation, enabling integration with external thermodynamic databases and constitutive models.

## ABI Specification

- **Versioning:** Providers must publish a descriptor containing `SF_MATERIAL_ABI_VERSION_1`. Consumers rely on `struct_size` to maintain backward compatibility, reading only the fields known to the consumer version.
- **Batched interface.** The callback `sf_material_evaluate` accepts arrays of temperature, absolute pressure,
  and composition records. Each result supplies density, $c_p$, dynamic viscosity, thermal conductivity,
  and the isobaric density derivative.
- **Thread Safety:** The provider callback must be thread-safe and must not propagate C++ exceptions across the ABI boundary.

## Provider Obligations

- **Units & Context:** Providers are responsible for defining the ordering, SI units, and valid domains of input composition arrays. The ABI acts as a raw data container; it does not perform unit conversion or composition inference.
- **Error Handling:** The callback must return defined `SF_MATERIAL_*` status codes. On failure, partial outputs must be discarded by the consumer. Diagnostic messages must be provided as NUL-terminated strings within the allocated capacity.

## C++ Consumption Contract

`MaterialProvider` from `SimpleFluid::Materials` copies the descriptor and
borrows its name, context, and callback. Use it for synchronous evaluation
while those resources are alive. The `evaluate(inputs, outputs)` overload
preserves caller outputs on error. Use `evaluate_staged` with reusable,
unpublished storage. It validates the inputs, fills all five fields of every
output with NaNs, and checks the complete result after the callback succeeds.
Scratch may contain partial results on failure. An empty batch skips the callback.

Use `SharedMaterialProvider` to store a provider in a field updater. Supply a
`std::shared_ptr<const Owner>` whose `descriptor()` returns the v1 descriptor.
The owner keeps the name, context, and callback code alive. If the application
loads a module, its owner must retain the module until the context is destroyed.
The application controls registration and module loading.

## Isobaric field updates

Link `SimpleFluid::Equations` and include `equations/MaterialFieldUpdater.hh`.
`material_model_options` evaluates a reference state and initializes density,
$c_p$, viscosity, and conductivity with density feedback still disabled.
`make_material_field_updater` binds the same provider to an exact mesh handle
and an owned `IsobaricMaterialState`. It reads owned temperatures in Kelvin
and supplies a fixed absolute pressure in Pa. Gauge pressure and velocity
are ignored. Constant composition retains the provider's ordering and units
without normalization.

Each callback instance reuses its input and result buffers. Copies share the
immutable provider and state mapping and start with independent empty buffers.
Invoke an instance serially. Every call evaluates the current temperature,
including a retry at the same time after a rollback.
Ranks with zero owned cells skip provider evaluation.

The updater validates the full local batch before writing any of the four
owned fields. `MaterialPropertyFields::update()` reduces callback failures
across ranks and synchronizes overlap values after success. On a collective
failure a successful peer may already have written its owned values. The
coupler restores those values and their ghosts as part of its transaction.
Standalone callers that require the same distributed guarantee must take a
material snapshot collectively and restore it after rejection.
