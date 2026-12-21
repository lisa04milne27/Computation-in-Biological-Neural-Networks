import datetime
from typing import Literal

from options.meta_learner_options import (
    chemicalEnum,
    modelEnum,
    sizeEnum,
    typeOfFeedbackEnum,
)


class RunnerOptions:
    """
    Options for the metal learner
    """

    def __init__(
        self,
        model: modelEnum,
        modelPath: str = None,
        results_subdir: str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        seed: int = 0,
        size: sizeEnum = sizeEnum.normal,
        save_results: bool = True,
        metatrain_dataset_1: str = None,
        metatrain_dataset_2: str = None,
        metatrain_dataset_3: str = None,
        shift_labels_2: int = 0,
        shift_labels_3: int = 0,
        display: bool = True,
        numberOfClasses_1: int = 5,
        numberOfClasses_2: int = 5,
        numberOfClasses_3: int = 5,
        dataset_name: Literal["EMNIST", "FASHION-MNIST", "COMBINED"] = "FASHION-MNIST",
        chemicalInitialization: chemicalEnum = chemicalEnum.same,
        trainFeedback: bool = False,
        trainSameFeedback: bool = False,
        feedbackModel: modelEnum = modelEnum.complex,
        minTrainingDataPerClass_1: int = 40,
        maxTrainingDataPerClass_1: int = 60,
        minTrainingDataPerClass_2: int = 40,
        maxTrainingDataPerClass_2: int = 60,
        minTrainingDataPerClass_3: int = 40,
        maxTrainingDataPerClass_3: int = 60,
        queryDataPerClass: int = 10,
        typeOfFeedback: typeOfFeedbackEnum = typeOfFeedbackEnum.FA,
        dimOut: int = 47,
        data_repetitions: int = 1,
        wta: bool = False,
        chemical_analysis: bool = False,
        scalar_min: float = 0.0,
        scalar_variance_reduction: int = -1,
        low_Dim_Feedback: int = -1,
        split=False,
        split_min_number_of_tasks=2,
        split_max_number_of_tasks=5,
        trajectory_analysis=False,
        chemical_accuracy=False,
        hessian_analysis=False,
    ):

        self.model = model
        self.modelPath = modelPath
        self.size = size
        self.seed = seed
        self.save_results = save_results
        self.results_subdir = results_subdir
        self.metatrain_dataset_1 = metatrain_dataset_1
        self.metatrain_dataset_2 = metatrain_dataset_2
        self.metatrain_dataset_3 = metatrain_dataset_3
        self.shift_labels_2 = shift_labels_2
        self.shift_labels_3 = shift_labels_3
        self.display = display
        self.numberOfClasses_1 = numberOfClasses_1
        self.numberOfClasses_2 = numberOfClasses_2
        self.numberOfClasses_3 = numberOfClasses_3
        self.dataset_name = dataset_name
        self.chemicalInitialization = chemicalInitialization
        self.trainFeedback = trainFeedback
        self.trainSameFeedback = trainSameFeedback
        self.feedbackModel = feedbackModel
        self.minTrainingDataPerClass_1 = minTrainingDataPerClass_1
        self.maxTrainingDataPerClass_1 = maxTrainingDataPerClass_1
        self.minTrainingDataPerClass_2 = minTrainingDataPerClass_2
        self.maxTrainingDataPerClass_2 = maxTrainingDataPerClass_2
        self.minTrainingDataPerClass_3 = minTrainingDataPerClass_3
        self.maxTrainingDataPerClass_3 = maxTrainingDataPerClass_3
        self.queryDataPerClass = queryDataPerClass
        self.typeOfFeedback = typeOfFeedback
        self.dimOut = dimOut
        self.data_repetitions = data_repetitions
        self.wta = wta
        self.chemical_analysis = chemical_analysis
        self.scalar_min = scalar_min
        self.scalar_variance_reduction = scalar_variance_reduction
        self.low_Dim_Feedback = low_Dim_Feedback
        self.split = split
        self.split_min_number_of_tasks = split_min_number_of_tasks
        self.split_max_number_of_tasks = split_max_number_of_tasks
        self.trajectory_analysis = trajectory_analysis
        self.chemical_accuracy = chemical_accuracy
        self.hessian_analysis = hessian_analysis

    def __str__(self):
        string = ""
        for key, value in vars(self).items():
            string += f"{key}: {value}\n"
        return string
