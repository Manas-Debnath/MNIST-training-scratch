# MNIST Neural Network - FINAL FIXED VERSION
using MLDatasets
using Random

# Load data
train_data = MLDatasets.MNIST(split=:train)
test_data = MLDatasets.MNIST(split=:test)
x_train_raw, y_train_raw = train_data[:]
x_test_raw, y_test_raw = test_data[:]

# Normalize and reshape
train_x = Float32.(reshape(x_train_raw, 28*28, :)) ./ 255
test_x = Float32.(reshape(x_test_raw, 28*28, :)) ./ 255

# Initialize parameters
Random.seed!(42)
function init_param()
    W1 = randn(Float32, 128, 784) * sqrt(Float32(2/784))
    b1 = zeros(Float32, 128, 1)
    W2 = randn(Float32, 64, 128) * sqrt(Float32(2/128))
    b2 = zeros(Float32, 64, 1)
    W3 = randn(Float32, 10, 64) * sqrt(Float32(2/64))
    b3 = zeros(Float32, 10, 1)
    return W1, b1, W2, b2, W3, b3
end

# Activation functions
relu(x) = max.(0, x)
function softmax(x)
    ex = exp.(x .- maximum(x, dims=1))
    return ex ./ sum(ex, dims=1)
end

# Forward pass
function forward(x, params)
    W1, b1, W2, b2, W3, b3 = params
    z1 = W1 * x .+ b1
    a1 = relu(z1)
    z2 = W2 * a1 .+ b2
    a2 = relu(z2)
    z3 = W3 * a2 .+ b3
    a3 = softmax(z3)
    return z1, a1, z2, a2, z3, a3
end

# One-hot encoding
function one_hot(y)
    m = length(y)
    Y = zeros(Float32, 10, m)
    for i in 1:m
        Y[y[i] + 1, i] = 1
    end
    return Y
end

# Loss function
function cross_entropy(y_hat, Y)
    m = size(Y, 2)
    return -sum(Y .* log.(y_hat .+ 1f-8)) / m
end

# Backpropagation
function backward(x, y, params)
    W1, b1, W2, b2, W3, b3 = params
    z1, a1, z2, a2, z3, a3 = forward(x, params)
    m = size(x, 2)
    Y = one_hot(y)
    
    dz3 = a3 - Y
    dW3 = dz3 * a2' / m
    db3 = sum(dz3, dims=2) / m
    
    da2 = W3' * dz3
    dz2 = da2 .* (z2 .> 0)
    dW2 = dz2 * a1' / m
    db2 = sum(dz2, dims=2) / m
    
    da1 = W2' * dz2
    dz1 = da1 .* (z1 .> 0)
    dW1 = dz1 * x' / m
    db1 = sum(dz1, dims=2) / m
    
    return dW1, db1, dW2, db2, dW3, db3
end

# Update parameters
function update!(params, grads, lr)
    for i in 1:length(params)
        params[i] .-= lr .* grads[i]
    end
end

# ACCURACY FUNCTION - THE CORRECT WAY
function accuracy(x, y, params)
    _, _, _, _, _, a3 = forward(x, params)
    
    # Option 1: Most straightforward - loop through columns
    n = size(a3, 2)
    correct = 0
    for i in 1:n
        pred_class = argmax(a3[:, i]) - 1  # argmax returns Int, subtract 1 for class 0-9
        if pred_class == y[i]
            correct += 1
        end
    end
    
    return correct / n
end

# Alternative accuracy function using vectorization
function accuracy_v2(x, y, params)
    _, _, _, _, _, a3 = forward(x, params)
    
    # This creates a proper vector of predictions
    preds = [argmax(a3[:, i]) - 1 for i in 1:size(a3, 2)]
    
    return sum(preds .== y) / length(y)
end

# Training function
function train(train_x, y_train_raw, epochs=100, lr=0.1, batch_size=256)
    params = collect(init_param())
    n_samples = size(train_x, 2)
    
    for epoch in 1:epochs
        indices = randperm(n_samples)
        total_loss = 0.0
        n_batches = 0
        
        for i in 1:batch_size:n_samples
            batch_end = min(i + batch_size - 1, n_samples)
            batch_indices = indices[i:batch_end]
            
            x_batch = train_x[:, batch_indices]
            y_batch = y_train_raw[batch_indices]
            
            grads = backward(x_batch, y_batch, params)
            update!(params, grads, lr)
            
            _, _, _, _, _, a3 = forward(x_batch, params)
            loss = cross_entropy(a3, one_hot(y_batch))
            total_loss += loss
            n_batches += 1
        end
        
        avg_loss = total_loss / n_batches
        
        if epoch % 5 == 0 || epoch == 1
            # Use a subset for faster accuracy calculation during training
            subset_size = 5000
            subset_indices = 1:subset_size
            train_acc = accuracy(train_x[:, subset_indices], y_train_raw[subset_indices], params)
            println("Epoch $epoch | Loss = $(round(avg_loss, digits=4)) | Train Acc = $(round(train_acc*100, digits=2))%")
        else
            println("Epoch $epoch | Loss = $(round(avg_loss, digits=4))")
        end
    end
    
    return params
end

# Train
println("\n=== Training Neural Network ===")
params = train(train_x, y_train_raw, 700, 0.03, 128)

# Final evaluation
println("\n=== Final Evaluation ===")
train_acc = accuracy(train_x, y_train_raw, params)
test_acc = accuracy(test_x, y_test_raw, params)
println("Final Train Accuracy = $(round(train_acc*100, digits=2))%")
println("Final Test Accuracy  = $(round(test_acc*100, digits=2))%")

# Verify with alternative accuracy function
train_acc_v2 = accuracy_v2(train_x, y_train_raw, params)
test_acc_v2 = accuracy_v2(test_x, y_test_raw, params)
println("\nVerification with accuracy_v2:")
println("Train Accuracy V2 = $(round(train_acc_v2*100, digits=2))%")
println("Test Accuracy V2  = $(round(test_acc_v2*100, digits=2))%")