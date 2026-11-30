#include "Output_Layer.h"

Output_Layer::Output_Layer(Dimensions dimensions, Activation_Function af) : Neural_Layer(dimensions, af) {}

void Output_Layer::Build(Neural_Layer const* previousLayer) {
    _previousLayer_Dimensions = previousLayer->ReturnDimensions();
    this->_weights = std::unique_ptr<Tensor>(new Tensor(
                                                    _previousLayer_Dimensions.columns,
                                                    _dimensions.columns
                                                    ));
    this->_weights->AssignRandomValues();
    this->_bias = std::unique_ptr<float[]>(new float[_dimensions.columns]);
    memset(_bias.get(), 0.0f, _dimensions.columns * sizeof(float));
    _output = std::make_unique<Tensor>(Tensor(
                                        _dimensions.dimensions, 
                                        _previousLayer_Dimensions.channels, 
                                        _previousLayer_Dimensions.rows,
                                        _dimensions.columns
                                        ));
}

void Output_Layer::Training(bool train) {
    if (train) {
        _error = std::make_unique<Tensor>(Tensor(_dimensions.dimensions,1,1,_dimensions.columns));
        BuildGradient();
        _output->optimizeForTraining();
        _adamState.emplace(_weights->NumberOfElements());
        _adamStateBias.emplace(_dimensions.columns);
    } else {
        _error.reset();
        _gradient.reset();
        _output->optimizeForInference();
        _adamState.reset();
        _adamStateBias.reset();
    }
}

void Output_Layer::SetLossFunction(Loss loss) {
    this->_lossFunction = loss;
}

void Output_Layer::ResetLoss() {
    this->_loss = 0.0f;
    this->_batchesInIteration = 0;
}

float Output_Layer::ReturnLoss() const {
    return (_loss / _batchesInIteration);
}

void Output_Layer::PrintMetaData() {
    std::cout<<"output layer: ("
                <<_previousLayer_Dimensions.columns
                <<","<<_dimensions.columns
                <<")\n";
}

Tensor const* Output_Layer::ForwardPropogate(Tensor const* input) {
    _input = input;
    _output->Matmul(*_input, *_weights.get(), _bias.get(), ReturnActivationFunction());
    return _output.get();
}

void Output_Layer::PrintFinalResults() {
    std::cout<<"Final results: ";
    _output.get()->Print();
    std::cout<<std::endl;
}

void Output_Layer::SetActiveDimensions(int batch_size) {
    this->_output->SetActiveDimension(batch_size);
    this->_error->SetActiveDimension(batch_size);
}

void Output_Layer::CalculateError(float **target) {
    _error->ResetTensor();
    float temp_loss = 0.0f;
    _batchesInIteration ++;
    auto lf = ReturnLossFunction();
    int output_size =_dimensions.columns;
    int active_dimension = _output->ReturnActiveDimension();
    const float *output = _output->ReturnData();
    
    for (int d = 0; d < active_dimension; d++) {
        int current_dimensions = d * output_size;
        temp_loss += lf(output, target[d], current_dimensions, output_size);
        for (int i_o = 0; i_o < output_size; ++ i_o) {
            float error_value = target[d][i_o] - output[current_dimensions + i_o];
           _error->setNeuron(d, i_o, error_value);
        }
    }
    _loss += temp_loss / (float)active_dimension;
}

Tensor * Output_Layer::ReturnError() const {
    return _error.get();
}

auto Output_Layer::ReturnLossFunction() -> float (*)(const float*, float*, int, int) {
    if (_lossFunction == Loss::MSE) {
        return Loss_Function::mse;
    } else if (_lossFunction == Loss::ASE) {
        return Loss_Function::ase;
    } else {
        return Loss_Function::crossentropy;
    }
}

void Output_Layer::PrintError() {
    std::cout <<", Loss: "
            << _loss / _batchesInIteration
            <<std::endl;
}
  
Tensor* Output_Layer::Backpropogate(Tensor* gradient) {

    gradient->ApplyDerivative(*_output, ReturnActivationFunctionDerivative());

    const float *gradient_data = gradient->ReturnData();
    int active_dim = _output->ReturnActiveDimension();
    int num_outputs = _dimensions.columns;

    AdamState& biasAdam = _adamStateBias.value();

    for (int col = 0; col < num_outputs; col++) {
        float sum = 0.0f;
        for (int d = 0; d < active_dim; d++) {
            sum += gradient_data[d * num_outputs + col];
        }
        biasAdam.gradientAccumulation[col] += sum / active_dim;
    }

    biasAdam.t++;

    const float bias_correction1 = 1.0f - std::pow(biasAdam.beta1, biasAdam.t);
    const float bias_correction2 = 1.0f - std::pow(biasAdam.beta2, biasAdam.t);

    for (int col = 0; col < num_outputs; col++) {
        const float g = biasAdam.gradientAccumulation[col];

        biasAdam.m[col] = biasAdam.beta1 * biasAdam.m[col] + (1.0f - biasAdam.beta1) * g;
        biasAdam.v[col] = biasAdam.beta2 * biasAdam.v[col] + (1.0f - biasAdam.beta2) * g * g;

        const float m_hat = biasAdam.m[col] / bias_correction1;
        const float v_hat = biasAdam.v[col] / bias_correction2;

        _bias.get()[col] += Tensor::_learningRate * m_hat / (std::sqrt(v_hat) + biasAdam.epsilon);

        biasAdam.gradientAccumulation[col] = 0.0f;
    }
    
    // update weights
    _gradient->UpdateGradients(*gradient, *_weights);
    _weights->UpdateWeights(*gradient, *_input, _adamState.value());

    return _gradient.get();
}