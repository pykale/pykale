# Version  0.2.3

#### Other Changes

* [#621](https://github.com/pykale/pykale/pull/621): Release 0.2.2
* [#624](https://github.com/pykale/pykale/pull/624): Remove pandas version constraint
* [#630](https://github.com/pykale/pykale/pull/630): Cap torch below 2.13 and drop Python 3.10 support

# Version  0.2.2

#### New Features

* [#607](https://github.com/pykale/pykale/pull/607): Add named-input and Gaussian multimodal fusion - KaleCancer & KaleCardiac migration
* [#609](https://github.com/pykale/pykale/pull/609): Add masked Gaussian product of experts - KaleCardiac migration
* [#613](https://github.com/pykale/pykale/pull/613): Add Gaussian averaging and hierarchical fusion methods - KaleCardiac migration
* [#616](https://github.com/pykale/pykale/pull/616): Add reusable evaluation metrics - KaleCancer & KaleCardiac migration

#### Bug Fixes

* [#612](https://github.com/pykale/pykale/pull/612): Download SVHN test data from verified UCSD mirror
* [#619](https://github.com/pykale/pykale/pull/619): Fix MNIST-M download by replacing six.moves.urllib with standard-library urllib

#### Code Improvements

* [#614](https://github.com/pykale/pykale/pull/614): Bump setuptools from 84.0.0 to 84.2.1
* [#615](https://github.com/pykale/pykale/pull/615): Update matplotlib version requirement

# Version  0.2.1

#### New Features

* [#588](https://github.com/pykale/pykale/pull/588): Add optional dataset checksum verification and download.py hardening

#### Bug Fixes

* [#569](https://github.com/pykale/pykale/pull/569): Fix mutable default argument in visualize_connectome (issue #543)
* [#570](https://github.com/pykale/pykale/pull/570): Fix black version pin in dev_requires (issue #539)
* [#571](https://github.com/pykale/pykale/pull/571): Fix Shell Injection in construct_logger - use subprocess instead of os.system
* [#574](https://github.com/pykale/pykale/pull/574): Fix cross-DataFrame index alignment in bin_wise_bound_eval and bin_wise_errors
* [#575](https://github.com/pykale/pykale/pull/575): Correct "seperated" to "separated" in uncertainty result keys
* [#576](https://github.com/pykale/pykale/pull/576): Correct empty-bin scoring and replace magic sentinel in bin_wise_bound_eval
* [#577](https://github.com/pykale/pykale/pull/577): Default protonet_loss device to CUDA only when available
* [#578](https://github.com/pykale/pykale/pull/578): Use the model device instead of hard-coded .cuda() in SignalImageVAE
* [#580](https://github.com/pykale/pykale/pull/580): Load datasets with weights_only=True to prevent arbitrary code execution
* [#581](https://github.com/pykale/pykale/pull/581): Replace eval() with getattr()/int() to prevent arbitrary code execution
* [#594](https://github.com/pykale/pykale/pull/594): Drop version specifiers from isort known_third_party

#### Code Improvements

* [#579](https://github.com/pykale/pykale/pull/579): Handle optimizers without a scheduler in WDGRLTrainer.configure_optimizers
* [#582](https://github.com/pykale/pykale/pull/582): Reduce parameter complexity in plot_cumulative and evaluate_correlations
* [#583](https://github.com/pykale/pykale/pull/583): Group bin-wise errors in a single linear pass
* [#584](https://github.com/pykale/pykale/pull/584): Introduce BoundsEvaluator and ErrorsEvaluator
* [#585](https://github.com/pykale/pykale/pull/585): Use the ResultKeys constant for the concatenated-targets result key
* [#586](https://github.com/pykale/pykale/pull/586): Remove commented-out dead code in gradient_penalty
* [#587](https://github.com/pykale/pykale/pull/587): Unify optimizer kwarg validation across trainers
* [#591](https://github.com/pykale/pykale/pull/591): Update pillow requirement from >=12.2.0 to >=12.3.0
* [#592](https://github.com/pykale/pykale/pull/592): Bump setuptools from 82.0.1 to 84.0.0

#### Tests

* [#537](https://github.com/pykale/pykale/pull/537): Add AdamW tests

# Version  0.2.0

#### New Features

* [#281](https://github.com/pykale/pykale/pull/281): Add quantile binning for uncertainty estimation including error bound estimation and evaluation metrics
* [#360](https://github.com/pykale/pykale/pull/360): Add multimodal neural network for multimodal data integration with AVMNIST example
* [#361](https://github.com/pykale/pykale/pull/361): Add MOGONET for multiomics integration
* [#395](https://github.com/pykale/pykale/pull/395): Create main.py, cross_validation for multisite_neuroimg_adapt example
* [#407](https://github.com/pykale/pykale/pull/407): Add prototypical network
* [#437](https://github.com/pykale/pykale/pull/437): Add mida_trainer pipeline
* [#458](https://github.com/pykale/pykale/pull/458): Add example DrugBAN PyG
* [#460](https://github.com/pykale/pykale/pull/460): Update cross-validation for transductive domain adaptation
* [#463](https://github.com/pykale/pykale/pull/463): Add symmetric weights and connectome vizualization
* [#464](https://github.com/pykale/pykale/pull/464): Implement AutoMIDAClassificationTrainer and MIDA enhancement
* [#471](https://github.com/pykale/pykale/pull/471): Add multimodal tri-stream pre-training and fine-tuning for image and signal modalities
* [#475](https://github.com/pykale/pykale/pull/475): Add feature importance interpretation to MOGONET example
* [#476](https://github.com/pykale/pykale/pull/476): Allow custom param_grid for AutoMIDAClassificationTrainer
* [#477](https://github.com/pykale/pykale/pull/477): Add Integrated Gradients interpretation method and minor refinements

#### Bug Fixes

* [#423](https://github.com/pykale/pykale/pull/423): Update the default checkpoint (ckpt) resume and test file name to None
* [#444](https://github.com/pykale/pykale/pull/444): Pin Torch to 2.0.0 to fix test OSError and update related packages
* [#445](https://github.com/pykale/pykale/pull/445): Pin torch to 2.3.0
* [#453](https://github.com/pykale/pykale/pull/453): Fix device allocation error and resolve type mismatches
* [#455](https://github.com/pykale/pykale/pull/455): Fix device allocation error, resolve type mismatches, and update repo configurations
* [#456](https://github.com/pykale/pykale/pull/456): Support Python 3.11 and stop support Python 3.8
* [#459](https://github.com/pykale/pykale/pull/459): Upgrade minimum sklearn version from 0.23.2 to 1.6.1
* [#472](https://github.com/pykale/pykale/pull/472): Fix auto-unwrapping in the multiomics example
* [#481](https://github.com/pykale/pykale/pull/481): Support torch 2.6
* [#482](https://github.com/pykale/pykale/pull/482): Set neurokit2<=0.2.11 in setup.py
* [#487](https://github.com/pykale/pykale/pull/487): Fix circular import and refactor correlation analysis
* [#494](https://github.com/pykale/pykale/pull/494): Update weight norm imports for DrugBAN
* [#511](https://github.com/pykale/pykale/pull/511): Fix torch-numpy type mismatch

#### Code Improvements

* [#383](https://github.com/pykale/pykale/pull/383): Update keyword param for pretrained ResNet
* [#401](https://github.com/pykale/pykale/pull/401): Upgrade to support PyTorch 2.0+ and Lightning 2.0+
* [#403](https://github.com/pykale/pykale/pull/403): Refine examples via unifying device settings and output folder names
* [#409](https://github.com/pykale/pykale/pull/409): Refactor ResNet
* [#417](https://github.com/pykale/pykale/pull/417): Add resume and test checkpoint loading to main.py in example/cifas_cn…
* [#426](https://github.com/pykale/pykale/pull/426): Refactor documentation and resolve module visibility issues
* [#429](https://github.com/pykale/pykale/pull/429): Cache preload data
* [#438](https://github.com/pykale/pykale/pull/438): Upgrade to support Numpy 2.0.0+
* [#441](https://github.com/pykale/pykale/pull/441): Refactor merge modules losses distance and metrics to one
* [#449](https://github.com/pykale/pykale/pull/449): Fix DANN torch2.0
* [#467](https://github.com/pykale/pykale/pull/467): Unify API for `mida_trainer` and `multi_domain_trainer`, and improve `mida_trainer` test
* [#469](https://github.com/pykale/pykale/pull/469): Refactor DomainNetSmallImage
* [#480](https://github.com/pykale/pykale/pull/480): Make the output of interpretation in cancer more clean
* [#483](https://github.com/pykale/pykale/pull/483): Refactor DrugBAN
* [#484](https://github.com/pykale/pykale/pull/484): Reorganize `kale.embed` APIs
* [#492](https://github.com/pykale/pykale/pull/492): Refactor uncertainty_quantile with BoxPlotter class
* [#497](https://github.com/pykale/pykale/pull/497): Support Python 3.12
* [#498](https://github.com/pykale/pykale/pull/498): Refactor Jaccard evaluation in uncertainty metrics
* [#502](https://github.com/pykale/pykale/pull/502): Refactor uncertainty quantiles by implementing QuantileBinningAnalyzer
* [#505](https://github.com/pykale/pykale/pull/505): Unify domain adapter loader
* [#508](https://github.com/pykale/pykale/pull/508): Refactor Squeeze-and-Excitation Layers
* [#509](https://github.com/pykale/pykale/pull/509): Stop support Python 3.9
* [#514](https://github.com/pykale/pykale/pull/514): Refactor/`embed.BaseCnn` address issue #513
* [#520](https://github.com/pykale/pykale/pull/520): Fix #518: [Refactor] Variable naming in CNN modules

#### Tests

* [#461](https://github.com/pykale/pykale/pull/461): Add codecov token for testing
* [#470](https://github.com/pykale/pykale/pull/470): Improve code test coverage
* [#491](https://github.com/pykale/pykale/pull/491): Improve test coverage for `predict` APIs

#### Documentation Updates

* [#432](https://github.com/pykale/pykale/pull/432): Refine test ReadMe
* [#436](https://github.com/pykale/pykale/pull/436): Fix bugs of greek letters in docstring
* [#493](https://github.com/pykale/pykale/pull/493): Update `embed` ReadMe
* [#499](https://github.com/pykale/pykale/pull/499): Add workshop and tutorial repository links
* [#501](https://github.com/pykale/pykale/pull/501): Update EMBC workshop link

# Version  0.1.2

#### New Features

* [#348](https://github.com/pykale/pykale/pull/348): Create stale workflow
* [#356](https://github.com/pykale/pykale/pull/356): Update CIFAR CNNTransformer example to Lightning
* [#358](https://github.com/pykale/pykale/pull/358): Add option to log messages to terminal
* [#365](https://github.com/pykale/pykale/pull/365): Update project.yml for the new project board
* [#370](https://github.com/pykale/pykale/pull/370): Support py3.10 and remove py3.7

#### Bug Fixes

* [#372](https://github.com/pykale/pykale/pull/372): Update IPython version from <9.0 to <8.13 to support Python 3.8

#### Code Improvements

* [#345](https://github.com/pykale/pykale/pull/345): Add file path as a dicom dataset attribute
* [#346](https://github.com/pykale/pykale/pull/346): Update the polypharmacy example and GripNet implementation
* [#385](https://github.com/pykale/pykale/pull/385): Refactor input parameter of the data loader in PolypharmacyDataset class
* [#386](https://github.com/pykale/pykale/pull/386): Refactor documentation and resolve module visibility issues in PyKale

# Version  0.1.1

#### New Features

* [#338](https://github.com/pykale/pykale/pull/338): Improve GripNet implementation
* [#339](https://github.com/pykale/pykale/pull/339): Add setup options
* [#340](https://github.com/pykale/pykale/pull/340): Update reading DICOM and marker visualization

#### Code Improvements

* [#341](https://github.com/pykale/pykale/pull/341): Update Colab installation and add notebook hook
* [#342](https://github.com/pykale/pykale/pull/342): Add arguments to visualize and rename examples

#### Documentation Updates

* [#337](https://github.com/pykale/pykale/pull/337): Update GripNet example name and contributing guidelines
* [#343](https://github.com/pykale/pykale/pull/343): Clarify python version supported

# Version  0.1.0

#### New Features

* [#246](https://github.com/pykale/pykale/pull/246): Add MIDA, CoIRLS, distribution plot, and brain example

#### Bug Fixes

* [#322](https://github.com/pykale/pykale/pull/322): Add pre-commit dependency for black and click
* [#330](https://github.com/pykale/pykale/pull/330): Fix problems of tests for Python version 3.7, 3.8 and 3.9

#### Code Improvements

* [#284](https://github.com/pykale/pykale/pull/284): Update DICOM reading and image visualization
* [#320](https://github.com/pykale/pykale/pull/320): Add code scanning
* [#321](https://github.com/pykale/pykale/pull/321): Fix cardiac MRI example visualization number of columns
* [#331](https://github.com/pykale/pykale/pull/331): Update cmr example landmark visualization

#### Documentation Updates

* [#333](https://github.com/pykale/pykale/pull/333): Update docs and readme for 0.1.0 release

# Version  0.1.0rc5

#### New Features

* [#251](https://github.com/pykale/pykale/pull/251): MFSAN support 1D input
* [#273](https://github.com/pykale/pykale/pull/273): Add topk & multitask topk accuracies

#### Bug Fixes

* [#244](https://github.com/pykale/pykale/pull/244): Update getting indicies with torch.where
* [#254](https://github.com/pykale/pykale/pull/254): Fix bugs for upgrading PyTroch-lightning to 1.5
* [#256](https://github.com/pykale/pykale/pull/256) & [#257](https://github.com/pykale/pykale/pull/257): Update for PyTorch 1.10 and Torchvision 0.11.1
* [#286](https://github.com/pykale/pykale/pull/286): Update ipython requirement from <8.0 to <9.0

#### Code Improvements

* [#240](https://github.com/pykale/pykale/pull/240): Refractor the code to save the images instead of opening them at runtime
* [#271](https://github.com/pykale/pykale/pull/271): Fix doc build, improve docstrings and MPCA pipeline fit efficiency
* [#272](https://github.com/pykale/pykale/pull/272): Update progress_bar for PyTorch Lightning & change 'target' abbreviation
* [#283](https://github.com/pykale/pykale/pull/283): "val" in variable names to "valid"

#### Tests

* [#258](https://github.com/pykale/pykale/pull/258): Use pyparsing 2.4.7 in test

#### Documentation Updates

* [#228](https://github.com/pykale/pykale/pull/228): Zenodo json
* [#243](https://github.com/pykale/pykale/pull/243): Clarify PR template
* [#282](https://github.com/pykale/pykale/pull/282): Clarify when to request review and prefer just one label

# Version  0.1.0rc4

#### Code Improvements

* [#218](https://github.com/pykale/pykale/pull/218): Change logger in digits and action examples
* [#219](https://github.com/pykale/pykale/pull/219): Update three notebooks
* [#222](https://github.com/pykale/pykale/pull/222): Add multi source example
* [#224](https://github.com/pykale/pykale/pull/224): Merge all image accesses to a unique API

#### Tests

* [#221](https://github.com/pykale/pykale/pull/221): Add notebook "smoke tests" to CI

#### Documentation Updates

* [#225](https://github.com/pykale/pykale/pull/225): Update readme & fix colab imgaug
* [#229](https://github.com/pykale/pykale/pull/229): Add DOI to readme
* [#235](https://github.com/pykale/pykale/pull/235): Fix typo and hyperlink

# Version  0.1.0rc3

#### New Features

* [#196](https://github.com/pykale/pykale/pull/196): Add Google Drive Download API
* [#197](https://github.com/pykale/pykale/pull/197): Multi domain loader and office data access
* [#210](https://github.com/pykale/pykale/pull/210): Multi-source domain adaptation SOTA

#### Code Improvements

* [#201](https://github.com/pykale/pykale/pull/201): No "extras", only "normal" or "dev" installs

#### Tests

* [#178](https://github.com/pykale/pykale/pull/178): Reduce tests for video
* [#188](https://github.com/pykale/pykale/pull/188): Create download_path directory in conftest.py
* [#189](https://github.com/pykale/pykale/pull/189): Create test_sampler.py and update doc for tests
* [#200](https://github.com/pykale/pykale/pull/200): Nightly test run

#### Documentation Updates

* [#165](https://github.com/pykale/pykale/pull/165): Notebook tutorial for the bindingdb_deepdta example
* [#199](https://github.com/pykale/pykale/pull/199): CMR PAH notebook example
* [#207](https://github.com/pykale/pykale/pull/207): Restructure notebook tutorial docs
* [#212](https://github.com/pykale/pykale/pull/212): Describe use of YAML

#### Other Changes

* [#187](https://github.com/pykale/pykale/pull/187): Add dependabot
* [#205](https://github.com/pykale/pykale/pull/205): Update data dirs

# Version  0.1.0rc2

#### New Features

* [#149](https://github.com/pykale/pykale/pull/149): Add digits notebook with Binder and Colab
* [#151](https://github.com/pykale/pykale/pull/151): Add class subset selection
* [#159](https://github.com/pykale/pykale/pull/159): Add interpret module

#### Code Improvements

* [#132](https://github.com/pykale/pykale/pull/132): Create file download module
* [#138](https://github.com/pykale/pykale/pull/138): Change action_domain_adapter.py to video_domain_adapter.py
* [#144](https://github.com/pykale/pykale/pull/144): Move gait data to pykale/data
* [#157](https://github.com/pykale/pykale/pull/157): Add concord_index calculation into DeepDTA

#### Tests

* [#127](https://github.com/pykale/pykale/pull/127): Add video_access tests
* [#134](https://github.com/pykale/pykale/pull/134): Add tests for image and video CNNs
* [#136](https://github.com/pykale/pykale/pull/136): Add tests for domain adapter
* [#137](https://github.com/pykale/pykale/pull/137): Add tests for csv logger
* [#139](https://github.com/pykale/pykale/pull/139): Add tests for isonet
* [#145](https://github.com/pykale/pykale/pull/145): Add tests for video domain adapter
* [#150](https://github.com/pykale/pykale/pull/150): Add tests for gripnet
* [#156](https://github.com/pykale/pykale/pull/156): Remove empty tests and MNIST test

#### Documentation Updates

* [#133](https://github.com/pykale/pykale/pull/133): Add quote from Kevin@facebook
* [#143](https://github.com/pykale/pykale/pull/143): Add "new feature" group
* [#160](https://github.com/pykale/pykale/pull/160): Update docs w.r.t. CIKM submission

# Version  0.1.0rc1

**Important**: Rename `master` to `main`.

#### Code Improvements

* [#92](https://github.com/pykale/pykale/pull/92): Update action domain adaptation pipeline and modules (big PR)
* [#123](https://github.com/pykale/pykale/pull/123): Merge prep_cmr with image_transform plus tests

#### Tests

* [#104](https://github.com/pykale/pykale/pull/104): Test attention_cnn
* [#107](https://github.com/pykale/pykale/pull/107): Do only CI test multiple python versions on Linux
* [#122](https://github.com/pykale/pykale/pull/122): Test deep_dta

#### Documentation Updates

* [#106](https://github.com/pykale/pykale/pull/106): Update the readmes of docs, examples, and tests
* [#120](https://github.com/pykale/pykale/pull/120): Update PR for changelog, cherry pick, and test re-run tip
* [#121](https://github.com/pykale/pykale/pull/121): Update new logos
* [#125](https://github.com/pykale/pykale/pull/125): Update documentation, esp. guidance on how to use pykale

# Version  0.1.0b3

#### Code Improvements

* [#84](https://github.com/pykale/pykale/pull/84): Auto assign to the default project
* [#91](https://github.com/pykale/pykale/pull/91): MPCA pipeline
* [#93](https://github.com/pykale/pykale/pull/93): Fix black config and rerun
* [#97](https://github.com/pykale/pykale/pull/97): Add changelog CI and update logo

#### Dependencies

* [#82](https://github.com/pykale/pykale/pull/82): Remove requirements in examples and update setup

#### Tests

* [#70](https://github.com/pykale/pykale/pull/70): Add tests for utils.print
* [#80](https://github.com/pykale/pykale/pull/80): Extend automated test matrix and rename lint
* [#85](https://github.com/pykale/pykale/pull/85): Test utils logger
* [#87](https://github.com/pykale/pykale/pull/87): Test cifar/digit_access and downgrade black
* [#90](https://github.com/pykale/pykale/pull/90): Test mpca
* [#94](https://github.com/pykale/pykale/pull/94): Update test guidelines

#### Documentation Updates

* [#81](https://github.com/pykale/pykale/pull/81): Docs update version and installation
* [#88](https://github.com/pykale/pykale/pull/88): Automatically sort documented members by source order
* [#89](https://github.com/pykale/pykale/pull/89): Disable automatic docstring inheritance from parent class


# Changelog

This changelog is updated for each new release.
