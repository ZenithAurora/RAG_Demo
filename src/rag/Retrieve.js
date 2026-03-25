/**
 * 检索前 k 个最相似的结果
 */

import { getEmbedding } from './Embedding.js';
import { cosineSimilarity } from '../utils/CalcCosinSimilarity.js';

export async function retrieve(query, documents, docVectors, topK = 2) {
  const queryVector = await getEmbedding(query);
  const similarities = docVectors.map((vec, idx) => ({
    text: documents[idx],
    score: cosineSimilarity(queryVector, vec)
  }));
  similarities.sort((a, b) => b.score - a.score);
  return similarities.slice(0, topK);
}