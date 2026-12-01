import pytest
import torch
import numpy as np
from torch.utils.data import TensorDataset
from matplotlib import pyplot as plt
import matplotlib
import os


# To test:
# python -m pytest tests/test_all.py -v
#
# To get code coverage:
# python -m pytest --cov=flexAE tests/test_all.py
#
# To get code coverage html report to see which lines we missed:
# python -m pytest --cov=flexAE tests/test_all.py --cov-report=html



INIT_SETTINGS = [
    {
        "include_variational" : incl_var, 
        "include_scatter" :  incl_scat, 
        "include_error_head" :  incl_err, 
        "include_classifier" :  incl_class
     }
     for incl_var in [False, True]
     for incl_scat in [False, True]
     for incl_err in [False, True]
     for incl_class in [False, True]
]




### Initialize model tests
# Tests whether the model initializes with multiple different inputs.
class TestModelInitializes:

    def test_model_initializes_default_settings(self):
        from flexAE import flexAE

        model = flexAE()

        assert isinstance(model, flexAE)


    def test_model_initializes_simple(self):
        from flexAE import flexAE

        model = flexAE(
            input_dim = 4, 
            hidden_dim = [4,4], 
            latent_dim = 2, 
            classifier_dim=[4,4]
            )

        assert isinstance(model, flexAE)



    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_model_initializes(self, settings):
        from flexAE import flexAE

        model = flexAE(
            input_dim = 4, 
            hidden_dim = [4,4], 
            latent_dim = 2, 
            classifier_dim=[4,4],
            **settings
            )

        assert isinstance(model, flexAE)



### Encode method tests
# Tests whether the encode method runs with multiple different inputs and whether the outputs have correct dimensions.
class TestModelEncodes:

    def test_model_encode_simple(self):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        x = torch.randn(n_sample,input_dim)

        encode_output = model.encode(x)
        mu = encode_output['mu']

        assert mu.shape == (n_sample, latent_dim)


    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_model_encode(self, settings):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                **settings
                )

        x = torch.randn(n_sample,input_dim)

        if settings['include_error_head']:
            x_err = torch.abs(torch.randn(n_sample,input_dim))
        else:
            x_err = None

        encode_output = model.encode(x, x_err)
        mu = encode_output['mu']

        assert mu.shape == (n_sample, latent_dim)

        if settings['include_variational']:
            logvar = encode_output['logvar']
            assert logvar.shape == (n_sample, latent_dim)



    @pytest.mark.parametrize(
            "n_sample, input_dim, latent_dim", 
            [
                (n_sample, input_dim, latent_dim)
                for n_sample in [5,10,15]
                for input_dim in [3,6,9]
                for latent_dim in [2,4,8]
            ],
    )
    def test_model_encode_multiple_sizes(self, n_sample, input_dim, latent_dim):
        from flexAE import flexAE


        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        x = torch.randn(n_sample,input_dim)

        encode_output = model.encode(x)
        mu = encode_output['mu']

        assert mu.shape == (n_sample, latent_dim)



### Decode method tests
# Tests whether the decode method runs with multiple different inputs and whether the outputs have correct dimensions.
class TestModelDecodes:

    def test_model_decode_simple(self):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        z = torch.randn(n_sample,latent_dim)
        decode_output = model.decode(z)
        assert decode_output.shape == (n_sample, input_dim)




    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_model_decode(self, settings):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                **settings
                )

        z = torch.randn(n_sample,latent_dim)
        decode_output = model.decode(z)
        assert decode_output.shape == (n_sample, input_dim)





    @pytest.mark.parametrize(
            "n_sample, input_dim, latent_dim", 
            [
                (n_sample, input_dim, latent_dim)
                for n_sample in [5,10,15]
                for input_dim in [3,6,9]
                for latent_dim in [2,4,8]
            ],
    )
    def test_model_decode_multiple_sizes(self, n_sample, input_dim, latent_dim):
        from flexAE import flexAE


        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        z = torch.randn(n_sample,latent_dim)

        decode_output = model.decode(z)
        assert decode_output.shape == (n_sample, input_dim)


### Classify method tests
# Tests whether the classify method runs with multiple different inputs and whether the outputs have correct dimensions.
class TestModelClassifies:

    def test_model_classifies_simple(self):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2
        num_classes = [2]

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                include_classifier=True,
                num_classes = num_classes
                )

        z = torch.randn(n_sample,latent_dim)
        classify_output = model.classify(z)

        assert len(classify_output) == len(num_classes)
        for i in range(len(num_classes)):
            assert classify_output[i].shape == (n_sample, num_classes[i])


    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_model_classifies(self, settings):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2
        num_classes = [2]

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                num_classes = num_classes,
                **settings
                )

        if settings['include_classifier']:
            z = torch.randn(n_sample,latent_dim)
            classify_output = model.classify(z)

            assert len(classify_output) == len(num_classes)
            for i in range(len(num_classes)):
                assert classify_output[i].shape == (n_sample, num_classes[i])





    @pytest.mark.parametrize(
            "n_sample, input_dim, latent_dim, num_classes", 
            [
                (n_sample, input_dim, latent_dim, num_classes)
                for n_sample in [5,10,15]
                for input_dim in [3,6,9]
                for latent_dim in [2,4,8]
                for num_classes in [[2],[3],[10], [2,3]]
            ],
    )
    def test_model_classify_multiple_sizes(self, n_sample, input_dim, latent_dim, num_classes):
        from flexAE import flexAE

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                include_classifier=True,
                num_classes = num_classes,
                )

        z = torch.randn(n_sample,latent_dim)
        classify_output = model.classify(z)

        assert len(classify_output) == len(num_classes)
        for i in range(len(num_classes)):
            assert classify_output[i].shape == (n_sample, num_classes[i])


### Forward pass tests
# Tests whether the forward pass runs with multiple different inputs and whether the outputs have correct dimensions.
class TestModelForwardPass:


    def test_model_forward_simple(self):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        x = torch.randn(n_sample,input_dim)
        forward_output = model(x)

        reconstructed_x = forward_output['reconstructed_x']
        mu = forward_output['mu']

        assert reconstructed_x.shape == (n_sample, input_dim)
        assert mu.shape == (n_sample, latent_dim)


    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_model_forward(self, settings):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2
        num_classes = [2]

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                num_classes = num_classes,
                **settings
                )

        x = torch.randn(n_sample,input_dim)

        if settings['include_error_head']:
            x_err = torch.abs(torch.randn(n_sample,input_dim))
        else:
            x_err = None


        forward_output = model(x, x_err)

        reconstructed_x = forward_output['reconstructed_x']
        mu = forward_output['mu']

        assert reconstructed_x.shape == (n_sample, input_dim)
        assert mu.shape == (n_sample, latent_dim)

        if settings['include_variational']:
            logvar = forward_output['logvar']
            assert logvar.shape == (n_sample, latent_dim)

        if settings['include_scatter']:
            scatter = forward_output['scatter']
            assert scatter.shape == (n_sample, input_dim)

        if settings['include_classifier']:
            classification_prediction = forward_output['classification_prediction']

            if len(num_classes) == 1:
                classification_prediction.shape == (n_sample, num_classes[0])
            else:
                assert len(classification_prediction) == len(num_classes)
                for i in range(len(num_classes)):
                    assert classification_prediction[i].shape == (n_sample, num_classes[i])



    @pytest.mark.parametrize(
            "n_sample, input_dim, latent_dim, num_classes", 
            [
                (n_sample, input_dim, latent_dim, num_classes)
                for n_sample in [5,10,15]
                for input_dim in [3,6,9]
                for latent_dim in [2,4,8]
                for num_classes in [[2],[3],[10], [2,3]]
            ],
    )
    def test_model_forward_multiple_sizes(self, n_sample, input_dim, latent_dim, num_classes):
        from flexAE import flexAE

        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                num_classes = num_classes
                )

        x = torch.randn(n_sample,input_dim)
        forward_output = model(x)

        reconstructed_x = forward_output['reconstructed_x']
        mu = forward_output['mu']
        classification_prediction = forward_output['classification_prediction']

        assert reconstructed_x.shape == (n_sample, input_dim)
        assert mu.shape == (n_sample, latent_dim)

        
        if len(num_classes) == 1:
            classification_prediction.shape == (n_sample, num_classes[0])
        else:
            assert len(classification_prediction) == len(num_classes)
            for i in range(len(num_classes)):
                assert classification_prediction[i].shape == (n_sample, num_classes[i])





class TestModelLossFunctions:

    def test_weighted_mse_loss(self):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        x = torch.randn(n_sample,input_dim)
        x_err = torch.abs(torch.randn(n_sample,input_dim))
        recon_x = torch.randn(n_sample,input_dim)
        scatter = torch.randn(n_sample,input_dim)

        loss = model.get_weighted_mse_loss(x,x_err,recon_x,scatter, penalty = True)
        assert loss.shape == ()


    def test_KLD_loss(self):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        mu = torch.randn(n_sample,latent_dim)
        logvar = torch.randn(n_sample,latent_dim)

        loss = model.get_KLD_loss(mu, logvar)
        assert loss.shape == ()



    def test_CE_loss(self):
        from flexAE import flexAE

        n_sample = 10
        input_dim = 4
        latent_dim = 2
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        logits = torch.randn(10, 2)
        labels = torch.tensor(np.round(np.random.rand(10)), dtype=torch.long)

        loss = model.get_CE_loss(logits, labels)

        assert loss.shape == ()



    def test_loss_function_simple(self):
        from flexAE import flexAE
        
        n_sample = 10
        input_dim = 4
        latent_dim = 2
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )

        x = torch.randn(n_sample,input_dim)
        x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)

        results = model(x, x_err)

        loss, _, _, _ = model.loss_function(x, x_err, results, labels)

        assert loss.shape == ()


    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_loss_function(self, settings):
        from flexAE import flexAE
        
        n_sample = 10
        input_dim = 4
        latent_dim = 2
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                **settings
                )

        x = torch.randn(n_sample,input_dim)
        x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)

        results = model(x, x_err)
        loss, _, _, _ = model.loss_function(x, x_err, results, labels)

        assert loss.shape == ()



class TestModelTraining:

    def test_model_training_simple(self):
        '''
        Test whether the loss actually goes down during training.
        '''
        from flexAE import flexAE
                
        n_sample = 10
        input_dim = 4
        latent_dim = 2


        batch_size = 5
        epochs = 100
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )


        
        x = torch.randn(n_sample,input_dim)
        #x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        tensor_dataset = TensorDataset(x, labels)

        model.train_model(tensor_dataset, 
                          epochs = epochs,
                          learning_rate = learning_rate, 
                          batch_size = batch_size,
                          validation_split = validation_split)

        loss_start = model.total_loss_per_epoch[0]
        loss_end = model.total_loss_per_epoch[-1]
        loss_min = np.min(model.total_loss_per_epoch)
        loss_50p = np.percentile(model.total_loss_per_epoch, 50)
        loss_end_ish = np.median(model.total_loss_per_epoch[int(epochs*0.9):]) #median loss at last 10% of training

        #assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end}" #Can't actually do this due to random fluctuations
        assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_min}" #Minimum of whole curve
        assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_50p}" #50th percentile; testing that on the whole, curve went down
        assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end_ish}" #Median loss at last 10% of training


    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_model_training(self, settings):
        '''
        Test whether the loss actually goes down during training. Try all init settings.
        '''
        from flexAE import flexAE
                
        n_sample = 10
        input_dim = 4
        latent_dim = 2

        batch_size = 5
        epochs = 100
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                **settings
                )
        
        x = torch.randn(n_sample,input_dim)
        x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        if settings['include_error_head'] and settings['include_classifier']:
            tensor_dataset = TensorDataset(x, x_err, labels)

        if settings['include_error_head'] and settings['include_classifier'] == False:
            tensor_dataset = TensorDataset(x, x_err)

        if settings['include_error_head'] == False and settings['include_classifier']:
            tensor_dataset = TensorDataset(x, labels)

        if settings['include_error_head'] == False and settings['include_classifier'] == False:
            tensor_dataset = TensorDataset(x)

        

        model.train_model(tensor_dataset, 
                          epochs = epochs,
                          learning_rate = learning_rate, 
                          batch_size = batch_size,
                          validation_split = validation_split)


        loss_start = model.total_loss_per_epoch[0]
        loss_end = model.total_loss_per_epoch[-1]
        loss_min = np.min(model.total_loss_per_epoch)
        loss_50p = np.percentile(model.total_loss_per_epoch, 50)
        loss_end_ish = np.median(model.total_loss_per_epoch[int(epochs*0.9):]) #median loss at last 10% of training

        #assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end}" #Can't actually do this due to random fluctuations
        assert loss_min < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_min}" #Minimum of whole curve
        assert loss_50p < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_50p}" #50th percentile; testing that on the whole, curve went down
        assert loss_end_ish < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end_ish}" #Median loss at last 10% of training





    @pytest.mark.parametrize(
            "batch_size, epochs, learning_rate", 
            [
                (batch_size, epochs, learning_rate)
                for batch_size in [5,10]
                for epochs in [100,200]
                for learning_rate in [1e-2,1e-3]
            ],
    )
    def test_model_training_different_settings(self, batch_size, epochs, learning_rate):
        '''
        Test whether the loss actually goes down during training. Try a few different learning parameters.
        '''
        from flexAE import flexAE
                
        n_sample = 10
        input_dim = 4
        latent_dim = 2

        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )


        x = torch.randn(n_sample,input_dim)
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        tensor_dataset = TensorDataset(x, labels)

        model.train_model(tensor_dataset, 
                          epochs = epochs,
                          learning_rate = learning_rate, 
                          batch_size = batch_size,
                          validation_split = validation_split)


        loss_start = model.total_loss_per_epoch[0]
        loss_end = model.total_loss_per_epoch[-1]
        loss_min = np.min(model.total_loss_per_epoch)
        loss_50p = np.percentile(model.total_loss_per_epoch, 50)
        loss_end_ish = np.median(model.total_loss_per_epoch[int(epochs*0.9):]) #median loss at last 10% of training

        #assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end}" #Can't actually do this due to random fluctuations
        assert loss_min < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_min}" #Minimum of whole curve
        assert loss_50p < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_50p}" #50th percentile; testing that on the whole, curve went down
        assert loss_end_ish < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end_ish}" #Median loss at last 10% of training



class TestClassifierTraining:

    def test_classifier_training_simple(self):
        '''
        Test whether the loss actually goes down during training.
        '''
        from flexAE import flexAE
                
        n_sample = 10
        input_dim = 4
        latent_dim = 2


        batch_size = 5
        epochs = 100
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                include_classifier=True
                )


        
        x = torch.randn(n_sample,input_dim)
        #x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        tensor_dataset = TensorDataset(x, labels)

        model.train_model(tensor_dataset, 
                                  epochs = epochs,
                                  learning_rate = learning_rate, 
                                  batch_size = batch_size,
                                  validation_split = validation_split)

        model.train_classifier(tensor_dataset, 
                          epochs = epochs,
                          learning_rate = learning_rate, 
                          batch_size = batch_size,
                          validation_split = validation_split)

        loss_start = model.total_loss_per_epoch[0]
        loss_end = model.total_loss_per_epoch[-1]


        assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end}"


    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_classifier_training(self, settings):
        '''
        Test whether the loss actually goes down during training. Try all init settings.
        '''
        from flexAE import flexAE
                
        n_sample = 10
        input_dim = 4
        latent_dim = 2

        batch_size = 5
        epochs = 100
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                **settings
                )
        
        x = torch.randn(n_sample,input_dim)
        x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        if settings['include_error_head'] and settings['include_classifier']:
            tensor_dataset = TensorDataset(x, x_err, labels)

        if settings['include_error_head'] and settings['include_classifier'] == False:
            tensor_dataset = TensorDataset(x, x_err)

        if settings['include_error_head'] == False and settings['include_classifier']:
            tensor_dataset = TensorDataset(x, labels)

        if settings['include_error_head'] == False and settings['include_classifier'] == False:
            tensor_dataset = TensorDataset(x)


        if settings['include_classifier']:

            model.train_model(tensor_dataset, 
                                      epochs = epochs,
                                      learning_rate = learning_rate, 
                                      batch_size = batch_size,
                                      validation_split = validation_split)
            

            model.train_classifier(tensor_dataset, 
                            epochs = epochs,
                            learning_rate = learning_rate, 
                            batch_size = batch_size,
                            validation_split = validation_split)

            loss_start = model.total_loss_per_epoch[0]
            loss_end = model.total_loss_per_epoch[-1]

            assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end}"



    @pytest.mark.parametrize(
            "batch_size, epochs, learning_rate", 
            [
                (batch_size, epochs, learning_rate)
                for batch_size in [5,10]
                for epochs in [100,200]
                for learning_rate in [1e-2,1e-3]
            ],
    )
    def test_classifier_training_different_settings(self, batch_size, epochs, learning_rate):
        '''
        Test whether the loss actually goes down during training. Try a few different learning parameters.
        '''
        from flexAE import flexAE
                
        n_sample = 10
        input_dim = 4
        latent_dim = 2

        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                include_classifier = True
                )


        x = torch.randn(n_sample,input_dim)
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        tensor_dataset = TensorDataset(x, labels)

        model.train_model(tensor_dataset, 
                                  epochs = epochs,
                                  learning_rate = learning_rate, 
                                  batch_size = batch_size,
                                  validation_split = validation_split)
        

        model.train_classifier(tensor_dataset, 
                          epochs = epochs,
                          learning_rate = learning_rate, 
                          batch_size = batch_size,
                          validation_split = validation_split)

        loss_start = model.total_loss_per_epoch[0]
        loss_end = model.total_loss_per_epoch[-1]


        assert loss_end < loss_start,f"Loss at start: {loss_start}; loss at end: {loss_end}"



class TestPlottingMethods:
    """
    Not comparing/testing the actual plot pixel-by-pixel, but making sure the code actually runs.
    """
    @pytest.fixture(autouse=True)
    def cleanup_plots(self, monkeypatch):
        """Automatically close all figures after each test to prevent memory leaks."""

        matplotlib.use('Agg')
        monkeypatch.setattr(plt, "show", lambda: None)

        yield

        plt.close('all')

            

    def test_plotting_methods_simple(self):

        from flexAE import flexAE
                        
        n_sample = 10
        input_dim = 4
        latent_dim = 2

        batch_size = 5
        epochs = 10
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4]
                )


        x = torch.randn(n_sample,input_dim)
        #x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        tensor_dataset = TensorDataset(x, labels)

        model.train_model(tensor_dataset, 
                            epochs = epochs,
                            learning_rate = learning_rate, 
                            batch_size = batch_size,
                            validation_split = validation_split)

        model.plot_loss_per_epoch()
        model.plot_loss_stackplot()
        model.plot_learningrate_per_epoch()
        model.plot_feature_residuals_per_epoch()
        model.plot_feature_residuals_per_epoch_v2()
        model.plot_feature_residuals()
        if model.include_scatter:
            model.plot_feature_scatter_per_epoch()
            model.plot_feature_scatter_per_epoch_v2()
            model.plot_feature_scatter()
        model.compare_reconstructed_features(tensor_dataset)
        model.plot_mu_per_epoch()
        if model.include_variational:
            model.plot_logvar_per_epoch()
        model.parameter_summary(print_summary=False)
        model.parameter_summary(print_summary=True)


    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_plotting_methods(self, settings):
        from flexAE import flexAE
                        
        n_sample = 10
        input_dim = 4
        latent_dim = 2

        batch_size = 5
        epochs = 10
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                **settings
                )


        x = torch.randn(n_sample,input_dim)
        x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)


        if settings['include_error_head'] and settings['include_classifier']:
            tensor_dataset = TensorDataset(x, x_err, labels)

        if settings['include_error_head'] and settings['include_classifier'] == False:
            tensor_dataset = TensorDataset(x, x_err)

        if settings['include_error_head'] == False and settings['include_classifier']:
            tensor_dataset = TensorDataset(x, labels)

        if settings['include_error_head'] == False and settings['include_classifier'] == False:
            tensor_dataset = TensorDataset(x)


        model.train_model(tensor_dataset, 
                            epochs = epochs,
                            learning_rate = learning_rate, 
                            batch_size = batch_size,
                            validation_split = validation_split)

        model.plot_loss_per_epoch()
        model.plot_loss_stackplot()
        model.plot_learningrate_per_epoch()
        model.plot_feature_residuals_per_epoch()
        model.plot_feature_residuals_per_epoch_v2()
        model.plot_feature_residuals()
        if model.include_scatter:
            model.plot_feature_scatter_per_epoch()
            model.plot_feature_scatter_per_epoch_v2()
            model.plot_feature_scatter()
        model.compare_reconstructed_features(tensor_dataset)
        model.plot_mu_per_epoch()
        if model.include_variational:
            model.plot_logvar_per_epoch()
        model.parameter_summary(print_summary=False)



class TestLatentScore:

    def test_latent_score_simple(self):
        from flexAE import flexAE
                                
        n_sample = 40
        input_dim = 4
        latent_dim = 2

        batch_size = 5
        epochs = 10
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim = input_dim, 
                hidden_dim = [4,4], 
                latent_dim = latent_dim, 
                classifier_dim=[4,4],
                #**settings
                )

        x = torch.randn(n_sample,input_dim)
        #x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)

        tensor_dataset = TensorDataset(x, labels)

        model.train_model(tensor_dataset, 
                            epochs = epochs,
                            learning_rate = learning_rate, 
                            batch_size = batch_size,
                            validation_split = validation_split)
        
        model.build_latent_map(tensor_dataset)
        dist_score = model.get_latent_distance_score(x)

        assert dist_score.shape == (n_sample,)

    @pytest.mark.parametrize("settings", INIT_SETTINGS)
    def test_latent_score(self, settings):
            from flexAE import flexAE
                                    
            n_sample = 40
            input_dim = 4
            latent_dim = 2

            batch_size = 5
            epochs = 10
            learning_rate = 1e-2
            validation_split = 0.1
            
            model = flexAE(
                    input_dim = input_dim, 
                    hidden_dim = [4,4], 
                    latent_dim = latent_dim, 
                    classifier_dim=[4,4],
                    **settings
                    )

            x = torch.randn(n_sample,input_dim)
            x_err = torch.abs(torch.randn(n_sample,input_dim))
            labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)

            if settings['include_error_head'] and settings['include_classifier']:
                tensor_dataset = TensorDataset(x, x_err, labels)

            if settings['include_error_head'] and settings['include_classifier'] == False:
                tensor_dataset = TensorDataset(x, x_err)

            if settings['include_error_head'] == False and settings['include_classifier']:
                tensor_dataset = TensorDataset(x, labels)

            if settings['include_error_head'] == False and settings['include_classifier'] == False:
                tensor_dataset = TensorDataset(x)

            model.train_model(tensor_dataset, 
                                epochs = epochs,
                                learning_rate = learning_rate, 
                                batch_size = batch_size,
                                validation_split = validation_split)
            
            model.build_latent_map(tensor_dataset)
            dist_score = model.get_latent_distance_score(x)

            assert dist_score.shape == (n_sample,)


class TestSavingLoadingModel:

    def test_save_and_load_model_state_and_args(self, tmp_path):
        """
        Test that save_model and load_model correctly preserve architecture arguments,
        history tracking attributes, and neural network weights.
        """
        from flexAE import flexAE

        model = flexAE(
                input_dim=4,
                head_dim=[8],
                hidden_dim=[8, 4],
                latent_dim=2,
                classifier_dim=[4, 4]
            )


        save_dir = str(tmp_path / "saved_models")
        model_name = "test_run"
        file_name = "checkpoint_epoch_1"


        # Mutate some history attributes to verify restoration
        model.total_loss_per_epoch = [1.5, 1.2, 0.9]
        model.validation_loss_per_epoch = [1.6, 1.3, 1.0]


        # Save the model
        model.save_model(save_dir=save_dir, model_name=model_name, file_name=file_name)

        expected_path = os.path.join(save_dir, model_name, f"{file_name}.pt")
        assert os.path.exists(expected_path), "The .pt checkpoint file was not created."


        # Load the model back
        loaded_model = flexAE.load_model(save_dir=save_dir, model_name=model_name, file_name=file_name)

        # 1. Check reconstructed architecture parameters
        assert loaded_model.input_dim == model.input_dim
        assert loaded_model.hidden_dim == model.hidden_dim
        assert loaded_model.latent_dim == model.latent_dim
        assert loaded_model.include_variational == model.include_variational
        assert loaded_model.include_error_head == model.include_error_head

        # 2. Check history state restoration
        assert loaded_model.total_loss_per_epoch == [1.5, 1.2, 0.9]
        assert loaded_model.validation_loss_per_epoch == [1.6, 1.3, 1.0]

        # 3. Check weight equality across state dicts
        for param_name, orig_param in model.named_parameters():
            loaded_param = dict(loaded_model.named_parameters())[param_name]
            assert torch.equal(orig_param, loaded_param), f"Weights mismatched for layer {param_name}"





    def test_saving_during_training(self, tmp_path):
        """
        Test that consider_saving_model triggers 'best.pt', 'last.pt', and epoch_x.pt' during training
        """
        from flexAE import flexAE
        
        save_dir = str(tmp_path / "checkpoints")
        model_name = "model_testing"

        n_sample = 40
        input_dim = 4
        latent_dim = 2

        batch_size = 5
        epochs = 20
        learning_rate = 1e-2
        validation_split = 0.1
        
        model = flexAE(
                input_dim=input_dim,
                head_dim=[8],
                hidden_dim=[8, 4],
                latent_dim=latent_dim,
                classifier_dim=[4, 4]
            )

        x = torch.randn(n_sample,input_dim)
        #x_err = torch.abs(torch.randn(n_sample,input_dim))
        labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)
        tensor_dataset = TensorDataset(x, labels)



        model.setup_autosaving(
            save_dir=save_dir,
            model_name=model_name,
            save_last=True,
            save_best=True,
            save_every_n_epochs = 5
        )

        model_folder = os.path.join(save_dir, model_name)


        model.train_model(tensor_dataset, 
                        epochs = epochs,
                        learning_rate = learning_rate, 
                        batch_size = batch_size,
                        validation_split = validation_split)

        

        assert os.path.exists(os.path.join(model_folder, "best.pt"))
        assert os.path.exists(os.path.join(model_folder, "last.pt"))
        assert os.path.exists(os.path.join(model_folder, "epoch_5.pt"))
        assert os.path.exists(os.path.join(model_folder, "epoch_15.pt"))
        assert not os.path.exists(os.path.join(model_folder, "epoch_2.pt"))




def test_split_tensordataset():
    from flexAE import split_tensordataset

    n_sample = 40
    input_dim = 4

    x = torch.randn(n_sample,input_dim)
    x_err = torch.abs(torch.randn(n_sample,input_dim))
    labels = torch.tensor(np.round(np.random.rand(n_sample)), dtype=torch.long)

    tensor_dataset = TensorDataset(x, x_err, labels)

    split_fraction = 0.8
    train_dataset, val_dataset = split_tensordataset(tensor_dataset, train_fraction=split_fraction)

    assert np.allclose(len(train_dataset), np.round(split_fraction * n_sample))
    assert np.allclose(len(val_dataset), np.round((1-split_fraction) * n_sample))

