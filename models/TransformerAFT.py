import tensorflow as tf
from tensorflow.keras import layers, Model
import math


# ---------------------------
# Aggregation Layer (unchanged)
# ---------------------------
class AggregationLayer(layers.Layer):
    def __init__(self, aggreg="mean", **kwargs):
        super(AggregationLayer, self).__init__(**kwargs)
        self.aggreg = aggreg

    def call(self, inputs):
        if self.aggreg == "mean":
            return tf.reduce_mean(inputs, axis=1)
        elif self.aggreg == "max":
            return tf.reduce_max(inputs, axis=1)
        else:
            raise ValueError("Unsupported aggregation: use 'mean' or 'max'.")


# ---------------------------
# Dynamic Tanh Activation (unchanged)
# ---------------------------
class DynamicTanh(layers.Layer):
    def __init__(self, **kwargs):
        super(DynamicTanh, self).__init__(**kwargs)

    def build(self, input_shape):
        self.alpha = self.add_weight(name="alpha", shape=(1,), initializer='ones', trainable=True)
        self.beta = self.add_weight(name="beta", shape=(1,), initializer='zeros', trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        return tf.math.tanh(self.alpha * inputs + self.beta)


# ---------------------------
# Pairwise Features Function
# ---------------------------
def pairwise_lv_fts(xi, xj, num_outputs=4, eps=1e-8, for_onnx=False):
    """
    Compute pairwise features between particles xi and xj
    Based on ParT paper approach for pt, eta, phi coordinates
    
    Input format: xi, xj are (batch, 3, seq_len_i, seq_len_j) where dim=3 is [pt, eta, phi]
    """
    # Extract pt, eta, phi components
    pt_i, eta_i, phi_i = xi[:, 0:1, :, :], xi[:, 1:2, :, :], xi[:, 2:3, :, :]
    pt_j, eta_j, phi_j = xj[:, 0:1, :, :], xj[:, 1:2, :, :], xj[:, 2:3, :, :]
    
    # 1. Delta eta (pseudorapidity difference)
    delta_eta = eta_i - eta_j
    
    # 2. Delta phi (azimuthal angle difference) - handle periodic boundary
    delta_phi = phi_i - phi_j
    # Wrap phi differences to [-pi, pi]
    delta_phi = tf.math.atan2(tf.sin(delta_phi), tf.cos(delta_phi))
    
    # 3. Delta R (spatial separation in eta-phi plane)
    delta_R = tf.sqrt(delta_eta**2 + delta_phi**2 + eps)
    
    # 4. pT difference
    delta_pt = pt_i - pt_j
    
    # 5. pT ratio (log scale for numerical stability)
    pt_ratio = tf.math.log((pt_i + eps) / (pt_j + eps))
    
    # 6. Minimum pT (useful for soft radiation)
    min_pt = tf.minimum(pt_i, pt_j)
    
    # Concatenate all pairwise features
    features = tf.concat([delta_eta, delta_phi, delta_R, delta_pt, pt_ratio, min_pt], axis=1)
    
    # Project to desired output dimension if needed
    if num_outputs != 6:
        projection = layers.Dense(num_outputs)
        features = projection(tf.transpose(features, [0, 2, 3, 1]))
        features = tf.transpose(features, [0, 3, 1, 2])
    
    return features


def pairwise_x_fts(zi, zj, num_outputs=4):
    """
    Compute pairwise features for additional particle features (if any)
    Currently simplified since we focus on kinematic features
    """
    batch_size, dim, seq_len_i, seq_len_j = tf.shape(zi)[0], tf.shape(zi)[1], tf.shape(zi)[2], tf.shape(zj)[3]
    
    # Simple relative features for additional features
    z_sum = zi + zj
    z_diff = zi - zj
    z_ratio = tf.math.log((zi + 1e-8) / (zj + 1e-8))
    
    # Concatenate features
    features = tf.concat([z_sum, z_diff, z_ratio], axis=1)
    
    # Project to desired output dimension
    if num_outputs != 3:
        projection = layers.Dense(num_outputs)
        features = projection(tf.transpose(features, [0, 2, 3, 1]))
        features = tf.transpose(features, [0, 3, 1, 2])
    
    return features


# ---------------------------
# Pair Embed Full (converted from PyTorch)
# ---------------------------
class PairEmbedFull(layers.Layer):
    def __init__(
            self, pairwise_lv_dim, pairwise_x_dim, pairwise_input_dim, dims,
            remove_self_pair=False, use_pre_activation_pair=True, mode='concat',
            normalize_input=True, activation='gelu', eps=1e-8,
            for_onnx=False, **kwargs):
        super().__init__(**kwargs)
        
        self.pairwise_lv_dim = pairwise_lv_dim
        self.pairwise_x_dim = pairwise_x_dim
        self.pairwise_input_dim = pairwise_input_dim
        self.is_symmetric = (pairwise_lv_dim <= 5) and (pairwise_input_dim == 0)
        self.remove_self_pair = remove_self_pair
        self.mode = mode
        self.for_onnx = for_onnx
        self.out_dim = dims[-1]
        
        # Build embedding networks
        if self.mode == 'concat':
            input_dim = pairwise_lv_dim + pairwise_x_dim + pairwise_input_dim
            module_list = []
            if normalize_input:
                module_list.append(layers.BatchNormalization())
            
            current_dim = input_dim
            for dim in dims:
                module_list.extend([
                    layers.Conv1D(dim, 1),
                    layers.BatchNormalization(),
                    layers.Activation('gelu' if activation == 'gelu' else 'relu'),
                ])
                current_dim = dim
            
            if use_pre_activation_pair:
                module_list = module_list[:-1]  # Remove last activation
            
            self.embed = tf.keras.Sequential(module_list)
            
        elif self.mode == 'sum':
            if pairwise_lv_dim > 0:
                current_dim = pairwise_lv_dim
                module_list = []
                if normalize_input:
                    module_list.append(layers.BatchNormalization())
                
                for dim in dims:
                    module_list.extend([
                        layers.Conv1D(dim, 1),
                        layers.BatchNormalization(),
                        layers.Activation('gelu' if activation == 'gelu' else 'relu'),
                    ])
                    current_dim = dim
                
                if use_pre_activation_pair:
                    module_list = module_list[:-1]
                
                self.embed = tf.keras.Sequential(module_list)
            
            if pairwise_x_dim > 0:
                current_dim = pairwise_x_dim
                module_list = []
                if normalize_input:
                    module_list.append(layers.BatchNormalization())
                
                for dim in dims:
                    module_list.extend([
                        layers.Conv1D(dim, 1),
                        layers.BatchNormalization(),
                        layers.Activation('gelu' if activation == 'gelu' else 'relu'),
                    ])
                    current_dim = dim
                
                if use_pre_activation_pair:
                    module_list = module_list[:-1]
                
                self.x_embed = tf.keras.Sequential(module_list)
            
            if pairwise_input_dim > 0:
                current_dim = pairwise_input_dim
                module_list = []
                if normalize_input:
                    module_list.append(layers.BatchNormalization())
                
                for dim in dims:
                    module_list.extend([
                        layers.Conv1D(dim, 1),
                        layers.BatchNormalization(),
                        layers.Activation('gelu' if activation == 'gelu' else 'relu'),
                    ])
                    current_dim = dim
                
                if use_pre_activation_pair:
                    module_list = module_list[:-1]
                
                self.fts_embed = tf.keras.Sequential(module_list)
        else:
            raise RuntimeError('`mode` can only be `sum` or `concat`')

    def call(self, x, z, uu=None, training=None):
        # x: (batch, seq_len, v_dim)
        # z: (batch, seq_len, x_dim)  
        # uu: (batch, seq_len, seq_len, v_dim)
        assert (x is not None or uu is not None)
        
        # Get dimensions
        if x is not None:
            batch_size, seq_len, _ = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        else:
            batch_size, seq_len, _, _ = tf.shape(uu)[0], tf.shape(uu)[1], tf.shape(uu)[2], tf.shape(uu)[3]
        
        if self.is_symmetric and not self.for_onnx:
            # Create lower triangular indices
            i, j = tf.meshgrid(tf.range(seq_len), tf.range(seq_len), indexing='ij')
            mask = tf.logical_or(tf.less(i, j), tf.equal(i, j))
            if self.remove_self_pair:
                mask = tf.logical_and(mask, tf.not_equal(i, j))
            
            # Extract pairs
            if x is not None:
                x = tf.expand_dims(x, axis=2)  # (batch, seq_len, 1, v_dim)
                x = tf.tile(x, [1, 1, seq_len, 1])  # (batch, seq_len, seq_len, v_dim)
                xi = tf.boolean_mask(x, mask)  # (batch, num_pairs, v_dim)
                xj = tf.boolean_mask(tf.transpose(x, [0, 2, 1, 3]), mask)  # (batch, num_pairs, v_dim)
                x = pairwise_lv_fts(tf.expand_dims(xi, axis=1), tf.expand_dims(xj, axis=1))  # (batch, pairwise_lv_dim, num_pairs)
                x = tf.squeeze(x, axis=1)
            
            if z is not None:
                z = tf.expand_dims(z, axis=2)  # (batch, seq_len, 1, x_dim)
                z = tf.tile(z, [1, 1, seq_len, 1])  # (batch, seq_len, seq_len, x_dim)
                zi = tf.boolean_mask(z, mask)  # (batch, num_pairs, x_dim)
                zj = tf.boolean_mask(tf.transpose(z, [0, 2, 1, 3]), mask)  # (batch, num_pairs, x_dim)
                z = pairwise_x_fts(tf.expand_dims(zi, axis=1), tf.expand_dims(zj, axis=1))  # (batch, pairwise_x_dim, num_pairs)
                z = tf.squeeze(z, axis=1)
            
            if uu is not None:
                uu = tf.boolean_mask(uu, mask)  # (batch, num_pairs, pairwise_input_dim)
                uu = tf.transpose(uu, [0, 2, 1])  # (batch, pairwise_input_dim, num_pairs)
        else:
            if x is not None:
                x = tf.expand_dims(x, axis=2)  # (batch, seq_len, 1, v_dim)
                x = tf.tile(x, [1, 1, seq_len, 1])  # (batch, seq_len, seq_len, v_dim)
                x = pairwise_lv_fts(x, x)  # (batch, pairwise_lv_dim, seq_len, seq_len)
                
                if self.remove_self_pair:
                    # Remove self-pairs
                    mask = tf.eye(seq_len, dtype=tf.bool)
                    mask = tf.expand_dims(mask, axis=0)  # (1, seq_len, seq_len)
                    mask = tf.expand_dims(mask, axis=0)  # (1, 1, seq_len, seq_len)
                    x = tf.where(mask, tf.zeros_like(x), x)
                
                x = tf.reshape(x, [batch_size, self.pairwise_lv_dim, seq_len * seq_len])
            
            if uu is not None:
                uu = tf.reshape(uu, [batch_size, self.pairwise_input_dim, seq_len * seq_len])
        
        # Process features
        if self.mode == 'concat':
            pair_fts = []
            if x is not None:
                pair_fts.append(x)
            if z is not None:
                pair_fts.append(z)
            if uu is not None:
                pair_fts.append(uu)
            
            if len(pair_fts) == 1:
                pair_fts = pair_fts[0]
            else:
                pair_fts = tf.concat(pair_fts, axis=1)
            
            elements = self.embed(pair_fts, training=training)  # (batch, embed_dim, num_elements)
            
        elif self.mode == 'sum':
            elements = 0
            if x is not None:
                elements += self.embed(x, training=training)
            if z is not None:
                elements += self.x_embed(z, training=training)
            if uu is not None:
                elements += self.fts_embed(uu, training=training)
        
        # Reshape output
        if self.is_symmetric and not self.for_onnx:
            # Create full symmetric matrix
            y = tf.zeros([batch_size, self.out_dim, seq_len, seq_len], dtype=elements.dtype)
            
            # Create indices for lower triangular part
            i, j = tf.meshgrid(tf.range(seq_len), tf.range(seq_len), indexing='ij')
            mask = tf.logical_or(tf.less(i, j), tf.equal(i, j))
            if self.remove_self_pair:
                mask = tf.logical_and(mask, tf.not_equal(i, j))
            
            # Fill the matrix
            indices = tf.where(mask)
            y = tf.tensor_scatter_nd_update(y, indices, tf.transpose(elements, [0, 2, 1]))
            
            # Make symmetric
            y = tf.transpose(y, [0, 1, 3, 2])  # Transpose j and i
            y = tf.tensor_scatter_nd_update(y, indices, tf.transpose(elements, [0, 2, 1]))
            
        else:
            y = tf.reshape(elements, [batch_size, self.out_dim, seq_len, seq_len])
        
        return y


# ---------------------------
# AFT Full Implementation (following the paper)
# ---------------------------
class AFTFull(layers.Layer):
    def __init__(self, max_seqlen, dim, hidden_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.max_seqlen = max_seqlen
        
        # Projections as in the paper
        self.to_q = layers.Dense(hidden_dim)
        self.to_k = layers.Dense(hidden_dim)
        self.to_v = layers.Dense(hidden_dim)
        self.project = layers.Dense(dim)
        
        # Position bias as in the paper: w_{t,t'} = u_t^T v_{t'}
        self.u = self.add_weight(
            'u',
            shape=(max_seqlen, hidden_dim // 4),  # d' = hidden_dim // 4
            initializer='glorot_uniform',
            trainable=True
        )
        self.v = self.add_weight(
            'v', 
            shape=(max_seqlen, hidden_dim // 4),
            initializer='glorot_uniform',
            trainable=True
        )

    def call(self, x, training=None):
        B = tf.shape(x)[0]
        T = tf.shape(x)[1]
        
        Q = self.to_q(x)  # [B, T, hidden_dim]
        K = self.to_k(x)  # [B, T, hidden_dim]  
        V = self.to_v(x)  # [B, T, hidden_dim]
        
        # Compute position bias: w_{t,t'} = u_t^T v_{t'}
        u_t = self.u[:T, :]  # [T, d']
        v_t = self.v[:T, :]  # [T, d']
        w = tf.matmul(u_t, v_t, transpose_b=True)  # [T, T]
        
        # Apply sigmoid to query as in paper
        Q_sig = tf.sigmoid(Q)  # [B, T, hidden_dim]
        
        # For each feature dimension, compute AFT operation
        outputs = []
        for d in range(self.hidden_dim):
            k_d = K[:, :, d]  # [B, T]
            v_d = V[:, :, d]  # [B, T]
            
            # Compute exp(K + w) for broadcasting
            exp_k_plus_w = tf.exp(k_d[:, None, :] + w[None, :, :])  # [B, T, T]
            
            # Weighted sum: sum over t'
            numerator = tf.reduce_sum(exp_k_plus_w * v_d[:, None, :], axis=2)  # [B, T]
            denominator = tf.reduce_sum(exp_k_plus_w, axis=2) + 1e-8  # [B, T]
            
            weighted_d = numerator / denominator  # [B, T]
            outputs.append(weighted_d)
        
        # Stack feature dimensions
        weighted = tf.stack(outputs, axis=2)  # [B, T, hidden_dim]
        
        # Element-wise multiply with sigmoid(Q)
        Yt = Q_sig * weighted  # [B, T, hidden_dim]
        
        return self.project(Yt)


# ---------------------------
# AFT Simple Implementation (following the paper)
# ---------------------------
class AFTSimple(layers.Layer):
    def __init__(self, max_seqlen, dim, hidden_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.hidden_dim = hidden_dim
        
        self.to_q = layers.Dense(hidden_dim)
        self.to_k = layers.Dense(hidden_dim) 
        self.to_v = layers.Dense(hidden_dim)
        self.project = layers.Dense(dim)

    def call(self, x):
        B = tf.shape(x)[0]
        T = tf.shape(x)[1]
        
        Q = self.to_q(x)  # [B, T, hidden_dim]
        K = self.to_k(x)  # [B, T, hidden_dim]
        V = self.to_v(x)  # [B, T, hidden_dim]

        # Apply sigmoid to query
        Q_sig = tf.sigmoid(Q)
        
        # Compute softmax of K along sequence dimension
        softmax_K = tf.nn.softmax(K, axis=1)  # [B, T, hidden_dim]
        
        # Weighted sum for each position (broadcast the global context)
        global_context = tf.reduce_sum(softmax_K * V, axis=1, keepdims=True)  # [B, 1, hidden_dim]
        global_context = tf.tile(global_context, [1, T, 1])  # [B, T, hidden_dim]
        
        # Element-wise multiply with sigmoid(Q)
        Yt = Q_sig * global_context
        
        return self.project(Yt)


# ---------------------------
# AFT Local Implementation (following the paper)
# ---------------------------
class AFTLocal(layers.Layer):
    def __init__(self, max_seqlen, dim, hidden_dim=64, s=32, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.max_seqlen = max_seqlen
        self.s = s
        
        self.to_q = layers.Dense(hidden_dim)
        self.to_k = layers.Dense(hidden_dim)
        self.to_v = layers.Dense(hidden_dim)
        self.project = layers.Dense(dim)
        
        # Factorized position bias
        self.u = self.add_weight(
            'u',
            shape=(max_seqlen, hidden_dim // 4),
            initializer='glorot_uniform',
            trainable=True
        )
        self.v = self.add_weight(
            'v',
            shape=(max_seqlen, hidden_dim // 4), 
            initializer='glorot_uniform',
            trainable=True
        )

    def create_local_mask(self, T):
        """Create local attention mask"""
        positions = tf.range(T, dtype=tf.float32)
        diff = tf.abs(positions[:, None] - positions[None, :])
        return tf.cast(diff < self.s, tf.float32)

    def call(self, x):
        B = tf.shape(x)[0]
        T = tf.shape(x)[1]
        
        Q = self.to_q(x)
        K = self.to_k(x)
        V = self.to_v(x)
        
        # Compute factorized position bias with local mask
        u_t = self.u[:T, :]
        v_t = self.v[:T, :]
        w = tf.matmul(u_t, v_t, transpose_b=True)  # [T, T]
        
        # Apply local mask
        local_mask = self.create_local_mask(T)
        w = w * local_mask
        
        Q_sig = tf.sigmoid(Q)
        
        # Apply AFT operation per feature dimension
        outputs = []
        for d in range(self.hidden_dim):
            k_d = K[:, :, d]
            v_d = V[:, :, d]
            
            exp_k_plus_w = tf.exp(k_d[:, None, :] + w[None, :, :])
            numerator = tf.reduce_sum(exp_k_plus_w * v_d[:, None, :], axis=2)
            denominator = tf.reduce_sum(exp_k_plus_w, axis=2) + 1e-8
            
            weighted_d = numerator / denominator
            outputs.append(weighted_d)
        
        weighted = tf.stack(outputs, axis=2)
        Yt = Q_sig * weighted
        
        return self.project(Yt)


# ---------------------------
# MLP Block
# ---------------------------
class MLP(layers.Layer):
    def __init__(self, dim, hidden_dim, dp=0.1, **kwargs):
        super().__init__(**kwargs)
        self.l1 = layers.Dense(hidden_dim)
        self.g1 = layers.Activation('gelu')
        self.l2 = layers.Dense(dim)
        self.d1 = layers.Dropout(dp)

    def call(self, x):
        x = self.l1(x)
        x = self.g1(x)
        x = self.d1(x)
        return self.l2(x)


# ---------------------------
# AFT Encoder Block
# ---------------------------
class AFTEncoderBlock(layers.Layer):
    def __init__(self, max_seqlen, dim, hidden_dim, aft_type="simple", p=0.1, **kwargs):
        super().__init__(**kwargs)
        
        # Choose AFT layer based on type
        if aft_type == "full":
            self.attn = AFTFull(max_seqlen, dim, hidden_dim)
        elif aft_type == "simple":
            self.attn = AFTSimple(max_seqlen, dim, hidden_dim)
        elif aft_type == "local":
            self.attn = AFTLocal(max_seqlen, dim, hidden_dim)
        else:
            raise ValueError(f"Unknown AFT type: {aft_type}. Choose from 'full', 'simple', 'local'")
            
        self.mlp = MLP(dim, hidden_dim)
        self.act1 = DynamicTanh()
        self.act2 = DynamicTanh()
        self.d1 = layers.Dropout(p)
        self.d2 = layers.Dropout(p)

    def call(self, x):
        attn_out = self.attn(x)
        out1 = self.act1(x + self.d1(attn_out))
        ffn_out = self.mlp(out1)
        return self.act2(out1 + self.d2(ffn_out))


# ---------------------------
# AFT Model Builder
# ---------------------------
def build_aft_transformer_classifier(
    num_particles,
    feature_dim,
    d_model=16,  # Match Linformer default
    d_ff=16,     # Match Linformer default
    output_dim=5,
    max_seqlen=150,
    p=0.1,
    num_layers=1,  # Match Linformer default
    aft_type="simple",
):
    inputs = layers.Input((num_particles, feature_dim))
    x = layers.Dense(d_model, activation="relu")(inputs)
    
    # No positional encoding - removed as requested
    
    # AFT encoder blocks
    for _ in range(num_layers):
        x = AFTEncoderBlock(max_seqlen, d_model, d_ff, aft_type=aft_type, p=p)(x)
    
    # Aggregation and final layers (matching Linformer structure)
    x = AggregationLayer("max")(x)
    x = layers.Dense(d_model, activation="relu")(x)
    
    # Output layer
    activation = "sigmoid" if output_dim == 1 else "softmax"
    outputs = layers.Dense(output_dim, activation=activation)(x)
    
    return Model(inputs, outputs)
