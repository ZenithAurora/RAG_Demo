/**
 * 加载嵌入模型，提供向量化函数
 */

import { pipeline } from '@xenova/transformers';

let embedder = null;

export async function initEmbedder() {
  if (!embedder) {
    embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
  }
  return embedder;
}

export async function getEmbedding(text) {
  const model = await initEmbedder();
  const result = await model(text, { pooling: 'mean', normalize: true });
  return Array.from(result.data);
}

