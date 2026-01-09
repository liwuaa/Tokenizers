using Tokenizers;

public class Program
{
    static void Main(string[] args)
    {


        var a = new SentenceSimilarityModel();
        //a.GetSimilarity("hello world", "hello world");
        Console.WriteLine(a.GetSimilarity("国王", "女王"));
        Console.WriteLine(a.GetSimilarity("天气预报", "明天天气怎么样"));
        var tools = new[]
        {
            "获取城市的天气预报",
            "预订国内或国际航班机票",  
            "搜索最近的科技新闻"
        };

        string query = "上海明天冷不冷？";
        Console.WriteLine($"\n查询: {query}");
        foreach (var tool in tools)
        {
            var sim = a.GetSimilarity(query, tool);
            Console.WriteLine($"  vs '{tool}': {sim:F4}");
        }
    }

}
