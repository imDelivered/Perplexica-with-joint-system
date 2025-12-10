import { ChatOllama } from '@langchain/ollama';
import { HumanMessage, SystemMessage } from '@langchain/core/messages';

// Configuration for Joints
const CONFIG = {
    ENTITY_MODEL: 'llama3.2:1b',
    SCORER_MODEL: 'qwen2.5:0.5b',
    FILTER_MODEL: 'llama3.2:1b',
    OLLAMA_BASE_URL: 'http://localhost:11434',
    TIMEOUT: 5000,
};

// Helper for robust JSON extraction
function extractJsonFromText(text: string): any {
    if (!text) return null;

    // 1. Try Markdown code blocks
    const codeBlockMatch = text.match(/```(?:json)?\s*([\s\S]*?)\s*```/);
    if (codeBlockMatch) {
        try {
            return JSON.parse(codeBlockMatch[1]);
        } catch (e) {
            // Fallback
        }
    }

    // 2. Scan for first { or [
    const firstBrace = text.search(/[\[\{]/);
    if (firstBrace !== -1) {
        const opener = text[firstBrace];
        const closer = opener === '{' ? '}' : ']';
        let stack = 0;

        for (let i = firstBrace; i < text.length; i++) {
            if (text[i] === opener) stack++;
            else if (text[i] === closer) stack--;

            if (stack === 0) {
                try {
                    return JSON.parse(text.substring(firstBrace, i + 1));
                } catch (e) {
                    // Continue searching if this one failed (nested/false positive?)
                }
            }
        }
    }

    try {
        return JSON.parse(text);
    } catch (e) {
        return null;
    }
}

export class EntityExtractorJoint {
    private model: ChatOllama;

    constructor() {
        this.model = new ChatOllama({
            baseUrl: CONFIG.OLLAMA_BASE_URL,
            model: CONFIG.ENTITY_MODEL,
            temperature: 0.1,
        });
    }

    async extract(query: string): Promise<any> {
        console.log(`[JOINT1:ENTITY] Extracting from: '${query}'`);

        const prompt = `You are a multi-entity extraction system.

    INSTRUCTIONS:
    1. Identify ALL distinct entities (people, places, things, events) in the query.
    2. CHECK FOR COMPARISONS: If the user compares items (e.g. "vs", "compare", "difference", "and"), set "is_comparison": true.
    3. EXTRACT ALIASES:
       - Aliases must be SYNONYMS (e.g. "Biggie" -> "The Notorious B.I.G.").
       - DO NOT list related people/rivals/family as aliases.

    Query: "${query}"

    Return ONLY valid JSON with this exact structure:
    {
      "is_comparison": true,
      "entities": [
        {"name": "Entity Name", "type": "person|place|event", "aliases": ["valid alias"]}
      ],
      "action": "what the user wants to know"
    }`;

        try {
            const response = await this.model.invoke([new HumanMessage(prompt)]);
            const content = response.content as string;
            const json = extractJsonFromText(content);

            // Validation and fallback logic
            if (!json || !json.entities) {
                throw new Error("Invalid structure");
            }

            console.log(`[JOINT1:ENTITY] Extracted: ${JSON.stringify(json.entities.map((e: any) => e.name))}`);
            return json;
        } catch (e) {
            console.error(`[JOINT1:ENTITY] Failed: ${e}`);
            return {
                is_comparison: false,
                entities: [{ name: query, type: 'unknown', aliases: [] }],
                action: 'information'
            };
        }
    }
}

export class ArticleScorerJoint {
    private model: ChatOllama;

    constructor() {
        this.model = new ChatOllama({
            baseUrl: CONFIG.OLLAMA_BASE_URL,
            model: CONFIG.SCORER_MODEL,
            temperature: 0.0,
        });
    }

    async score(entityInfo: any, articles: { title: string, url: string }[], topK: number = 5): Promise<{ title: string, url: string, score: number }[]> {
        if (articles.length === 0) return [];

        const entities = entityInfo.entities || [];
        const entitiesStr = entities.map((e: any) => `'${e.name}'`).join(", ");
        const action = entityInfo.action || 'information about';

        const articlesList = articles.map((a, i) => `${i + 1}. ${a.title}`).join("\n");

        console.log(`[JOINT2:SCORER] Scoring ${articles.length} articles for entities: ${entitiesStr}`);

        const prompt = `I will give you a list of Article Titles.
        You must select the ones relevant to ANY of these entities: ${entitiesStr}
        The user wants to: ${action}
        
        RULES:
        1. ONLY select titles from the provided INPUT LIST below.
        2. DO NOT output example titles.
        3. Output valid JSON only.
        
        INPUT LIST:
        ${articlesList}
        
        Rate each article 0-10 where:
        - 10 = Perfect match
        - 7-9 = Highly relevant
        - 0 = Not relevant
        
        Return ONLY a JSON array:
        [
          {"title": "Actual Title From List", "score": 10}
        ]`;

        try {
            const response = await this.model.invoke([new HumanMessage(prompt)]);
            const scores = extractJsonFromText(response.content as string);

            if (!Array.isArray(scores)) throw new Error("Not an array");

            // Map scores back to original objects
            const scoredArticles = [];

            // Helper for fuzzy match
            const normalize = (s: string) => s.toLowerCase().replace(/[,.:;'"-]+/g, '').trim();

            for (const s of scores) {
                const scoreVal = parseFloat(s.score);
                const sTitle = normalize(s.title);

                // Find matching original article
                const match = articles.find(a => {
                    const aTitle = normalize(a.title);
                    return aTitle === sTitle || aTitle.includes(sTitle) || sTitle.includes(aTitle);
                });

                if (match) {
                    scoredArticles.push({ ...match, score: scoreVal });
                }
            }

            // Sort
            scoredArticles.sort((a, b) => b.score - a.score);

            const result = scoredArticles.slice(0, topK);
            console.log(`[JOINT2:SCORER] Selected top ${result.length}: ${result.map(a => `${a.title} (${a.score})`).join(', ')}`);
            return result;

        } catch (e) {
            console.error(`[JOINT2:SCORER] Failed: ${e}`);
            // Fallback: return top K
            return articles.slice(0, topK).map(a => ({ ...a, score: 5 }));
        }
    }
}

export class ChunkFilterJoint {
    private model: ChatOllama;

    constructor() {
        this.model = new ChatOllama({
            baseUrl: CONFIG.OLLAMA_BASE_URL,
            model: CONFIG.FILTER_MODEL,
            temperature: 0.1
        });
    }

    async filter(query: string, chunks: { text: string }[], topK: number = 5): Promise<{ text: string, score: number }[]> {
        if (chunks.length === 0) return [];

        // Truncate chunks for prompt
        const chunkTexts = chunks.map((c, i) => `${i + 1}. ${c.text.substring(0, 300)}...`).join("\n\n");

        const prompt = `Rate these text chunks for how well they answer this query.

Query: ${query}

Chunks:
${chunkTexts}

Rate each chunk 0-10 where:
- 10 = Directly answers the query
- 7-9 = Highly relevant context
- 0 = Not relevant

Return ONLY a JSON array:
[
  {"chunk_id": 1, "score": 10}
]

Rate ALL chunks. No explanation, only JSON.`;

        try {
            const response = await this.model.invoke([new HumanMessage(prompt)]);
            let scores = extractJsonFromText(response.content as string);

            // Handle parsing nuances
            if (scores && !Array.isArray(scores) && scores.chunks) {
                scores = scores.chunks;
            }

            if (!Array.isArray(scores)) throw new Error("Not an array");

            const scoredChunks = [];
            for (const s of scores) {
                const idx = (s.chunk_id || s.id) - 1;
                if (idx >= 0 && idx < chunks.length) {
                    scoredChunks.push({ ...chunks[idx], score: parseFloat(s.score) });
                }
            }

            scoredChunks.sort((a, b) => b.score - a.score);
            return scoredChunks.slice(0, topK);

        } catch (e) {
            console.error(`[JOINT3:FILTER] Failed: ${e}`);
            return chunks.slice(0, topK).map(c => ({ ...c, score: 5 }));
        }
    }
}
