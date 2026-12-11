# Steppers for PDE solvers

# Placeholder: load py_library
# Placeholder: load py_test

package(
    default_visibility = ["//tf_quant_finance:__subpackages__"],
    licenses = ["notice"],
)

py_library(
    name = "steppers",
    srcs = [
        "__init__.py",
        "composite_stepper.py",
        "crank_nicolson.py",
        "douglas_adi.py",
        "explicit.py",
        "extrapolation.py",
        "implicit.py",
        "multidim_parabolic_equation_stepper.py",
        "oscillation_damped_crank_nicolson.py",
        "parabolic_equation_stepper.py",
        "weighted_implicit_explicit.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tf_quant_finance/utils",
        # tensorflow dep,
    ],
)

py_test(
    name = "parabolic_equation_stepper_test",
    size = "medium",
    timeout = "long",
    srcs = ["parabolic_equation_stepper_test.py"],
    shard_count = 12,
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tf_quant_finance",
        # test util,
        # absl/testing:parameterized dep,
        # numpy dep,
        # tensorflow dep,
    ],
)

py_test(
    name = "time_marching_schemes_test",
    size = "medium",
    srcs = ["time_marching_schemes_test.py"],
    shard_count = 1,
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tf_quant_finance",
        # test util,
        # absl/testing:parameterized dep,
        # numpy dep,
        # tensorflow dep,
    ],
)

py_test(
    name = "multidim_parabolic_equation_stepper_test",
    size = "medium",
    timeout = "long",
    srcs = ["multidim_parabolic_equation_stepper_test.py"],
    shard_count = 12,
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tf_quant_finance",
        # test util,
        # tensorflow dep,
    ],
)

py_test(
    name = "douglas_adi_scheme_test",
    size = "medium",
    srcs = ["douglas_adi_scheme_test.py"],
    shard_count = 1,
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tf_quant_finance",
        # test util,
        # numpy dep,
        # tensorflow dep,
    ],
)
