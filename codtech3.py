import tensorflow as tf
import numpy as np
from PIL import Image
import time

# --- 1. Helper Functions (Image Loading) ---

def load_img(path_to_img):
    """Loads an image and resizes it to a max dimension of 512."""
    max_dim = 512
    img = Image.open(path_to_img)
    
    # Resize while maintaining aspect ratio
    long = max(img.size)
    scale = max_dim / long
    img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.LANCZOS)
    
    img = np.array(img)
    # Ensure 3 channels (for PNGs with alpha)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
        
    img = np.expand_dims(img, axis=0)
    img = tf.keras.applications.vgg19.preprocess_input(img)
    return tf.convert_to_tensor(img, dtype=tf.float32)

def tensor_to_image(tensor):
    """
    Converts a VGG-preprocessed tensor back to a displayable image.
    This function REVERSES the vgg19.preprocess_input steps.
    """
    tensor = tensor.numpy() 
    
    # Remove the batch dimension
    if np.ndim(tensor) > 3:
        tensor = tensor[0]
    
    # --- Reverse the preprocessing ---
    # 1. Add the mean pixel values (in BGR order)
    tensor[:, :, 0] += 103.939
    tensor[:, :, 1] += 116.779
    tensor[:, :, 2] += 123.68
    
    # 2. Re-order from BGR to RGB
    tensor = tensor[:, :, ::-1]
    
    # 3. Clip to valid range [0, 255] and convert to integer
    tensor = np.clip(tensor, 0, 255).astype('uint8')
    
    return Image.fromarray(tensor)

# --- 2. Build the Style Transfer Model ---

def get_vgg_model(content_layers, style_layers):
    """Creates a VGG19 model that returns intermediate layer outputs."""
    vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
    vgg.trainable = False
    
    outputs = [vgg.get_layer(name).output for name in content_layers + style_layers]
    model = tf.keras.Model([vgg.input], outputs)
    return model

def gram_matrix(input_tensor):
    """Calculates the Gram matrix (style representation)."""
    result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
    return result / num_locations

# --- 3. Define the Loss Functions ---

def style_content_loss(outputs, content_targets, style_targets, content_weight, style_weight):
    style_outputs = outputs['style']
    content_outputs = outputs['content']
    
    # Content Loss
    content_loss = tf.add_n([tf.reduce_mean((content_outputs[name] - content_targets[name])**2) 
                             for name in content_outputs.keys()])
    content_loss *= content_weight / len(CONTENT_LAYERS)

    # Style Loss
    style_loss = tf.add_n([tf.reduce_mean((gram_matrix(style_outputs[name]) - style_targets[name])**2)
                           for name in style_outputs.keys()])
    style_loss *= style_weight / len(STYLE_LAYERS)
    
    total_loss = content_loss + style_loss
    return total_loss

# --- 4. The Main Training Step (Gradient Descent) ---

@tf.function()
def train_step(image, extractor, optimizer, content_targets, style_targets, content_weight, style_weight, tv_weight):
    """Performs one optimization step."""
    with tf.GradientTape() as tape:
        # Pass the image through the VGG model
        outputs = extractor(image)
        
        # Split the outputs
        style_outputs = outputs[:len(STYLE_LAYERS)]
        content_outputs = outputs[len(STYLE_LAYERS):]
        
        # Create dictionaries
        style_dict = {name: value for name, value in zip(STYLE_LAYERS, style_outputs)}
        content_dict = {name: value for name, value in zip(CONTENT_LAYERS, content_outputs)}
        
        model_outputs = {'content': content_dict, 'style': style_dict}
        
        # Calculate the total loss
        loss = style_content_loss(model_outputs, content_targets, style_targets, content_weight, style_weight)
        
        # --- THIS IS THE FIXED PART ---
        tv_loss = tv_weight * tf.reduce_sum(tf.image.total_variation(image))
        loss += tv_loss

    # Calculate gradients and apply them to the image
    grad = tape.gradient(loss, image)
    optimizer.apply_gradients([(grad, image)])
    
    return loss

# --- 5. Run the Style Transfer ---

# --- Configuration ---
CONTENT_PATH = 'content.jpg'
STYLE_PATH = 'style.jpg'
OUTPUT_PATH = 'generated.jpg'

# VGG19 layers for content and style
CONTENT_LAYERS = ['block5_conv2'] 
STYLE_LAYERS = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']

EPOCHS = 10
STEPS_PER_EPOCH = 100
LEARNING_RATE = 0.02

# Weights for blending
CONTENT_WEIGHT = 1e4
STYLE_WEIGHT = 1e-2
# --- NEW: Weight for the de-noising loss ---
TOTAL_VARIATION_WEIGHT = 30
# ---------------------

print("Loading images...")
content_image = load_img(CONTENT_PATH)
style_image = load_img(STYLE_PATH)

print("Building model and extracting features...")
extractor = get_vgg_model(CONTENT_LAYERS, STYLE_LAYERS)
style_outputs = extractor(style_image)[:len(STYLE_LAYERS)]
content_outputs = extractor(content_image)[len(STYLE_LAYERS):]

style_targets = {name: gram_matrix(value) for name, value in zip(STYLE_LAYERS, style_outputs)}
content_targets = {name: value for name, value in zip(CONTENT_LAYERS, content_outputs)}

print("Setting up optimization...")
generated_image = tf.Variable(content_image, dtype=tf.float32)
optimizer = tf.optimizers.Adam(learning_rate=LEARNING_RATE, beta_1=0.99, epsilon=1e-1)

print("Starting style transfer... This will take a few minutes.")
start_time = time.time()

for epoch in range(EPOCHS):
    for step in range(STEPS_PER_EPOCH):
        loss = train_step(
            generated_image, extractor, optimizer, 
            content_targets, style_targets, 
            CONTENT_WEIGHT, STYLE_WEIGHT, TOTAL_VARIATION_WEIGHT
        )
    
    # Save an intermediate image
    if (epoch + 1) % 5 == 0 or epoch == 0:
        intermediate_img = tensor_to_image(generated_image) # Use the new function
        intermediate_img.save(f'epoch_{epoch+1}.jpg')
        
        # This print statement should now work
        print(f"Epoch {epoch + 1}/{EPOCHS}, Loss: {loss.numpy():.2e}")

end_time = time.time()
print(f"Total time: {end_time - start_time:.1f} seconds")

# Save the final high-quality image
final_image = tensor_to_image(generated_image) # Use the new function
final_image.save(OUTPUT_PATH)
print(f"Style transfer complete. Image saved to {OUTPUT_PATH}")