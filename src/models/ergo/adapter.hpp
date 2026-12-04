// src/models/ergo/adapter.hpp - the Ergo adapter's factory.
#pragma once
#include "basalt/model/adapter.hpp"

namespace basalt::models::ergo {
std::unique_ptr<model::ModelAdapter> make_adapter();
}
