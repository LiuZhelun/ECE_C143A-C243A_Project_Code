
modelName = 'speechBaseline6'

args = {}
args['outputDir'] = modelName
args['datasetPath'] = 'ptDecoder_ctc'
args['seqLen'] = 150
args['maxTimeSeriesLen'] = 1200
args['batchSize'] = 96
args['lrStart'] = 0.05
args['lrEnd'] = 0.02
args['nUnits'] = 512
args['nBatch'] = 30000 #3000
args['nLayers'] = 4
args['seed'] = 0
args['nClasses'] = 40
args['nInputFeatures'] = 256
args['dropout'] = 0.2
args['whiteNoiseSD'] = 1
args['constantOffsetSD'] = 0.2
args['gaussianSmoothWidth'] = 2.0
args['strideLen'] = 4
args['kernelLen'] = 32
args['bidirectional'] = True
args['l2_decay'] = 1e-4

from neural_decoder.neural_decoder_trainer import trainModel

trainModel(args)