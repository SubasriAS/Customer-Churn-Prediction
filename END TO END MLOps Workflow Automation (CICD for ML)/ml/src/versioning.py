import os
import pickle

def version_model(model):
    """
    Versions a trained model by saving it with the next version number
    and updating the best_model.pkl file.

    Args:
        model: The trained model object to version.
    """
    models_dir = 'models/'

    # Get list of existing model_v*.pkl files
    existing_files = [f for f in os.listdir(models_dir) if f.startswith('model_v') and f.endswith('.pkl')]

    if existing_files:
        # Extract version numbers
        versions = [int(f.split('_v')[1].split('.pkl')[0]) for f in existing_files]
        next_version = max(versions) + 1
    else:
        next_version = 1

    # Save the model with the next version
    versioned_path = os.path.join(models_dir, f'model_v{next_version}.pkl')
    with open(versioned_path, 'wb') as f:
        pickle.dump(model, f)

    # Update best_model.pkl with the new model
    best_model_path = os.path.join(models_dir, 'best_model.pkl')
    with open(best_model_path, 'wb') as f:
        pickle.dump(model, f)