import pandas as pd
import numpy as np

def load_data(path):
    '''
    Loads the data from the csv file and generates the X,Y matrices for classes and observations.
    
    Params:
    path - the name of the csv file.
    
    Returns X and Y
    '''
    
    df = pd.read_csv(path,sep=';') 
    mat_df = np.array(df)
    
    class_data = mat_df[:,0]
    class_list = []
    for c in class_data:
        if c not in class_list:
            class_list.append(c)
    class_list.sort()
    
    for i in range(0,len(class_data)):
        ith_row = np.zeros_like(class_list)
        class_index = class_list.index(class_data[i])
        ith_row[class_index] = 1
        
        if i == 0:
            Y = np.array(ith_row)
        
        else:
            Y = np.vstack([Y,ith_row])
        
    
    X = mat_df[:, 1:]
    smallest_x = np.min(X)
    largest_x = np.max(X-smallest_x)
    X = (X - smallest_x) / largest_x
    
    return X,Y


def image_data(X,i):
    '''
    Makes a 28 by 28 matrix for an observation i (row i of X) to be displayed as image
    by matplotlib.
    
    Params:
    X - matrix of observations
    i - row of X, the specific observation number
    
    Returns the matrix for viewing.
    '''
    
    image_row = X[i,:]
    
    k = int(np.sqrt(len(image_row)))
    image_data = 1 - image_row[:k]
    for i in range(1, k):
        image_data = np.vstack([image_data,1 - image_row[k * i: k * (i+1)]])
        
    return image_data
    

def grad_llh(theta, X, Y):
    '''
    Computes the gradient for the LLH function.
        
    Params:
    theta - the point at which to compute the gradient
    X - the observation matrix
    Y - the class matrix.
    
    Returns the gradient at theta
    '''
    
    v_j_list = []
    w_j_list = []
    Q_i_list = []
    max_i_num_list = []
    
    # Calculate w_j and v_j
    for j in range(0, Y.shape[1] - 1):
        j_portion = theta[(X.shape[1] + 1) * j:(X.shape[1] + 1) * (j+1)]
        w_j_list.append(j_portion[1:])
        v_j_list.append(j_portion[0])
    
    # Calculate Normalizer and Normalized Q_i
    for i in range(0, X.shape[0]):
        x_i = X[i,:]
        max_num = 0
        
        for k in range(0, Y.shape[1] - 1):
            w_k = w_j_list[k]
            v_k = v_j_list[k]
            
            if v_k + w_k.T @ x_i > max_num:
                max_num = v_k + w_k.T @ x_i
        max_i_num_list.append(max_num)
        
        Q_i = np.exp(-max_i_num_list[i])    
        for k in range(0, Y.shape[1] - 1):
            w_k = w_j_list[k]
            v_k = v_j_list[k]
            Q_i += np.exp(v_k + w_k.T @ x_i - max_i_num_list[i])
        Q_i_list.append(Q_i)
    
    # Update the Gradients
    for j in range(0, Y.shape[1] - 1):
        grad_v_j = np.zeros(1)
        grad_w_j = np.zeros(len(w_j_list[j]))

        for i in range(0, X.shape[0]):
            x_i = X[i,:]
            Y_ij = Y[i,j]
            Q_i = Q_i_list[i]
            q_ij = np.exp(v_j_list[j] + w_j_list[j].T @ x_i - max_i_num_list[i]) / Q_i

            grad_v_j += (Y_ij - q_ij)
            grad_w_j += (Y_ij - q_ij) * x_i
            
        grad_segment = np.hstack([grad_v_j, grad_w_j])
        
        if j == 0:
            grad_F = grad_segment
        else:
            grad_F = np.hstack([grad_F,grad_segment])

    return grad_F


def bisection(grad, L, delta):
    '''
    Loads the data from the csv file and generates the X,Y matrices for classes and observations.
    
    Params:
    grad - the gradient of the function.
    L - the lower bound of alphas being considered.
    delta - the starting distance between L and U as well as the termination condition.
    
    Returns an alpha with approx. zero gradient.
    '''
    
    U = L + delta
    
    while grad(U) < 0:
        U = L + 2 * (U - L)
    
    while U - L > delta:
        M = 0.5 * (L + U)
        
        if grad(M) < 0:
            L = M
            
        elif grad(M) > 0:
            U = M
        
        else:
            L = M
            U = M
    return 0.5 * (L + U)


def line_search_BFGS(grad, x0, Binv0, delta, epsilon):
    '''
    Minimizes a function using BFGS
        
    Params:
    grad - gradient of the function being minimized.
    x0 - the starting point.
    Binv0 - the starting Bk
    delta - the termination condition when getting alpha.
    epsilon - the termination condition for the norm of the gradient.
    
    Returns approximately minimizer theta.
    '''
    
    x_list = [x0]
    xk = x0
    Bk_inv = Binv0
    grad_xk = grad(xk)
    while np.linalg.norm(grad_xk) > epsilon:
        pk = -Bk_inv @ grad(xk)
        
        def phi_grad(alpha):
            phi_gradient = np.dot(grad(xk + alpha * pk), pk)
            return phi_gradient
        
        alpha = bisection(phi_grad , 0, delta)
        xk =  xk + alpha * pk
        x_list.append(xk)
        prev_grad_xk = grad_xk
        grad_xk = grad(xk)
        
        y = grad_xk - prev_grad_xk
        s = xk - x_list[-2]
        first_term = np.eye(Bk_inv.shape[0]) - (np.outer(s,y)) / (s.T @ y)
        last_term = (np.outer(s,s)) / (s.T @ y)
        
        Bk_inv = first_term @ Bk_inv @ first_term.T + last_term
    return x_list


def mlogit(X,Y):
    '''
    Runs BFGS on the negative LLH function with parameters specified in the assignment.
        
    Params:
    X - observation matrix
    Y - class matrix
    
    Returns the theta that minimizes the negative LLH (maximizes LLH).
    '''
    
    d = Y.shape[1]
    p = X.shape[1]
    m = X.shape[0]
    delta = 10**-2
    fancy_p = m / 100 
    epsilon = 0.1 * np.sqrt(m * (d - 1) * (p + 1))
    Binv0 = (d/m) * np.eye((d-1) * (p+1))
    x0 = np.zeros((d-1) * (p+1))
    
    def grad(theta):
        return -grad_llh(theta,X,Y) + fancy_p * theta # the negative gradient as maximizing
    return line_search_BFGS(grad, x0, Binv0, delta, epsilon)[-1]


def mlogit_accuracy(theta, X, Y):
    '''
    Computes accuracy of predicted classes using a given theta.
    
    Params:
    theta - parameter used to make predictions using LLH
    X - observation matrix
    Y - actual class matrix
    
    Returns X and Y
    '''
    
    v_j_list = []
    w_j_list = []
    norm_Q_i_list = []
    Q_i_list = []
    max_i_num_list = []
    
    # Calculate w_j and v_j
    for j in range(0, Y.shape[1] - 1):
        j_portion = theta[(X.shape[1] + 1) * j:(X.shape[1] + 1) * (j+1)]
        w_j_list.append(j_portion[1:])
        v_j_list.append(j_portion[0])
    
    # Calculate Normalizer and Normalized Q_i
    for i in range(0, X.shape[0]):
        x_i = X[i,:]
        max_num = 0
        
        for k in range(0, Y.shape[1] - 1):
            w_k = w_j_list[k]
            v_k = v_j_list[k]
            
            if v_k + w_k.T @ x_i > max_num:
                max_num = v_k + w_k.T @ x_i
        max_i_num_list.append(max_num)
        
        norm_Q_i = np.exp(-max_i_num_list[i])   
        Q_i_hat = 1 
        for k in range(0, Y.shape[1] - 1):
            w_k = w_j_list[k]
            v_k = v_j_list[k]
            norm_Q_i += np.exp(v_k + w_k.T @ x_i - max_i_num_list[i])
            Q_i_hat += np.exp(v_k + w_k.T @ x_i)
        norm_Q_i_list.append(norm_Q_i)
        Q_i_list.append(Q_i_hat)
    
    total_sum = 0
    correct_counter = 0
    for i in range(0, X.shape[0]):
        x_i = X[i,:]
        Q_i = norm_Q_i_list[i]
        Q_i_hat = Q_i_list[i]
        probs = []
        for j in range(0, Y.shape[1]):
            if j < Y.shape[1] - 1:
                prob = np.exp(v_j_list[j] + w_j_list[j].T @ x_i - max_i_num_list[i]) / Q_i
                probs.append(prob)
            else:
                prob = 1 / Q_i_hat
                probs.append(prob)
            
        prediction = np.min(np.argmax(probs))
        actual = np.argmax(Y[i,:])
        
        total_sum += 1
        if prediction == actual:
            correct_counter += 1
            
    return correct_counter / total_sum


def train_test_split(X, Y, beta, seed):
    '''
    Splits the data matrix into a training data and a testing data.
        
    Params:
    X - observations.
    Y - classes.
    beta - proportion of data for training.
    seed - determines random sample of data used for training.
    
    Returns X and Y
    '''
    
    m = X.shape[0]
    
    if (beta * m) % 1 >= 0.5:
        m_train = int(((beta * m) + 1) // 1)
    else:
        m_train = int((beta * m) // 1)
    
    total_rows = np.array([i for i in range(0,Y.shape[0])])
    rng = np.random.default_rng(seed)
    train_indices = rng.choice(a=total_rows, size=m_train, replace=False)
    
    test_indices = []
    for i in total_rows:
        if not(i in train_indices):
            test_indices.append(i)
    
    X_train = X[train_indices,:]
    Y_train = Y[train_indices,:]
    X_test = X[test_indices,:]
    Y_test = Y[test_indices,:]
    
    return X_train, Y_train, X_test, Y_test
    

def split_mlogit_accuracies(X, Y):
    '''
    Maximizes LLH with training set. Predicts for both training set and testing set.
    Computes the accuracies for both sets.
        
    Params:
    X - observation matrix.
    Y - class matrix.
    
    Returns training and teting accuracies.
    '''
    
    X_train, Y_train, X_test, Y_test = train_test_split(X, Y, 0.7, 123456)
    
    theta = mlogit(X_train, Y_train)
    
    in_sample = mlogit_accuracy(theta, X_train, Y_train)
    out_sample = mlogit_accuracy(theta, X_test, Y_test)
    
    return in_sample, out_sample
    

X,Y = load_data('handwriting.csv')
print(image_data(X,1).shape)