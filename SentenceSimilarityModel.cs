using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Numerics.Tensors;
using Tokenizers.HuggingFace.Tokenizer;

namespace Tokenizers
{
    public class SentenceSimilarityModel
    {
        private readonly Tokenizer _tk;
        private readonly InferenceSession _session;

        public SentenceSimilarityModel(string modelPath, string tokenizerPath)
        {
            _tk = Tokenizer.FromFile(tokenizerPath);
            _session = new InferenceSession(modelPath);
        }

        public SentenceSimilarityModel()
        {
            _tk = Tokenizer.FromFile("C:\\Users\\liwu\\Desktop\\Tokenizers\\models\\tokenizer.json");
            _session = new InferenceSession("C:\\Users\\liwu\\Desktop\\Tokenizers\\models\\model.onnx");
        }


        /// <summary>
        /// 获取句子相似度
        /// </summary>
        /// <param name="text1"></param>
        /// <param name="text2"></param>
        /// <returns></returns>
        public float GetSimilarity(string text1, string text2)
        {
            var embedding1 = GetEmbeddings(text1);
            var embedding2 = GetEmbeddings(text2);
            return TensorPrimitives.CosineSimilarity(embedding1, embedding2);
        }

        public float GetSimilarity(float[] embedding1, float[] embedding2)
        {
            return TensorPrimitives.CosineSimilarity(embedding1, embedding2);
        }

        /// <summary>
        /// 获取句子嵌入度
        /// </summary>
        /// <param name="text"></param>
        /// <returns></returns>
        public float[] GetEmbeddings(string text)
        {
            var (sequenceLenght, inputs) = PrepareInputs(text);
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
            var outputTensor = results.First().AsEnumerable<float>().ToArray();
            //动态获取维度数,该参数由模型决定
            /*        模型            hidden_size
            bge - small - zh - v1.5   384
            bge - base - zh - v1.5    768
            bge - large - zh - v1.5   1024*/
            //int hiddenSize = outputTensor.Length / sequenceLenght;
            //float[] result=new float[hiddenSize];
            float[] result = new float[384];
            for (int i = 0; i < sequenceLenght; i++)
            {
                ReadOnlySpan<float> floats = new ReadOnlySpan<float>(outputTensor, i * 384, 384);
                TensorPrimitives.Add(floats, result, result);
            }

            TensorPrimitives.Divide(result, sequenceLenght, result);
            return result;
        }

        private (int, NamedOnnxValue[]) PrepareInputs(string text)
        {
            var encodings = _tk.Encode(text, true, includeTypeIds: true, includeAttentionMask: true).First();
            var sequenceLenght = encodings.Ids.Count;
            var inputIds = new DenseTensor<long>(encodings.Ids.Select(t => (long)t).ToArray(), new int[] { 1, sequenceLenght });
            var typeIds = new DenseTensor<long>(encodings.TypeIds.Select(t => (long)t).ToArray(), new int[] { 1, sequenceLenght });
            var attentionMask = new DenseTensor<long>(encodings.AttentionMask.Select(t => (long)t).ToArray(), new int[] { 1, sequenceLenght });

            return (sequenceLenght, new NamedOnnxValue[]
            {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("token_type_ids", typeIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask)
            });
        }
    }

}
