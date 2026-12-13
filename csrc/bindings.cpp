#include <torch/extension.h>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> forward(const at::Tensor&, const at::Tensor&,
    const at::Tensor&, bool, double);
std::tuple<at::Tensor, at::Tensor, at::Tensor> backward(const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, bool, double);

std::tuple<at::Tensor, at::Tensor, at::Tensor> precise_forward(const at::Tensor&,
    const at::Tensor&, const at::Tensor&, bool, double);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.def("backward", &backward);
    m.def("precise_forward", &precise_forward);
}
