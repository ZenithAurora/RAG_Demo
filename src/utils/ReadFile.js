/**
 * 读取知识库文件
 */

import fs from 'fs';

export function ReadFile() {
  const filePath = '../data/knowledge.txt';
  const content = fs.readFileSync(filePath, 'utf-8');
  const documents = content.split('\n').filter(line => line.trim());
  console.log(`✓ 加载了 ${documents.length} 条知识`);
  return documents;
}