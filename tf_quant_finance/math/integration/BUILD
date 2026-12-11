# Numerical integration methods.

# Placeholder: load py_library
# Placeholder: load py_test

package(
    default_visibility = ["//tf_quant_finance:__subpackages__"],
    licenses = ["notice"],
)

py_library(
    name = "integration",
    srcs = [
        "__init__.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":adaptive_update",
        ":gauss_constants",
        ":gauss_kronrod",
        ":gauss_legendre",
        ":integrate",
        ":simpson",
    ],
)

py_library(
    name = "integrate",
    srcs = [
        "integrate.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":gauss_constants",
        ":gauss_legendre",
        ":simpson",
        # tensorflow dep,
    ],
)

py_library(
    name = "simpson",
    srcs = [
        "simpson.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        # tensorflow dep,
    ],
)

py_library(
    name = "gauss_legendre",
    srcs = [
        "gauss_legendre.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":gauss_constants",
        # tensorflow dep,
    ],
)

py_library(
    name = "gauss_kronrod",
    srcs = [
        "gauss_kronrod.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":adaptive_update",
        ":gauss_constants",
        # tensorflow dep,
    ],
)

py_library(
    name = "adaptive_update",
    srcs = [
        "adaptive_update.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        # tensorflow dep,
    ],
)

py_library(
    name = "gauss_constants",
    srcs = [
        "gauss_constants.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        # tensorflow dep,
    ],
)

py_test(
    name = "integration_test",
    size = "medium",
    srcs = ["integration_test.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tf_quant_finance",
        # test util,
        # numpy dep,
        # tensorflow dep,
    ],
)
