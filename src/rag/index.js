import readline from 'readline';
import { ReadFile } from '../utils/ReadFile.js';
import { getEmbedding, initEmbedder } from './Embedding.js';
import { retrieve } from './Retrieve.js';
import { generatePrompt } from './Generate.js';

// 延迟函数，模拟处理过程
const delay = (ms) => new Promise(resolve => setTimeout(resolve, ms));

async function main() {
  console.log('\n' + '='.repeat(60));
  console.log('🤖 RAG 检索增强生成系统');
  console.log('='.repeat(60));

  // 1. 初始化嵌入模型
  console.log('\n[步骤 1/7] 初始化嵌入模型...');
  await delay(500);
  await initEmbedder();
  await delay(300);



  // 2. 用户输入问题
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout
  });

  const question = await new Promise((resolve) => {
    rl.question('[步骤 2/7] 请输入您的问题: ', (answer) => {
      rl.close();
      resolve(answer);
    });
  });
  await delay(500);



  // 3. 计算问题向量
  console.log('[步骤 3/7] 将问题转换为向量...');
  await delay(800);
  const queryVector = await getEmbedding(question);
  console.log(`✓ 向量维度: ${queryVector.length}`);
  console.log(`✓ 向量值: [${queryVector.slice(0, 5).map(v => v.toFixed(3)).join(', ')}...]\n\n`);
  await delay(500);



  // 4. 加载知识库并构建向量数据库
  console.log('[步骤 4/7] 构建向量数据库...');
  await delay(500);
  const documents = ReadFile();
  console.log('');
  
  // 构建向量数据库
  const vectorDatabase = [];
  const docVectors = [];
  
  for (let i = 0; i < documents.length; i++) {
    const doc = documents[i];
    const vec = await getEmbedding(doc);
    docVectors.push(vec);
    
    // 添加到向量数据库
    vectorDatabase.push({
      doc: doc,
      vec: vec.slice(0, 8).map(v => parseFloat(v.toFixed(3))) // 只保留前8维用于展示
    });
    
    await delay(300);
  }
  
  // 打印整个向量数据库
  console.log('📊 向量数据库构建完成:\n');
  
  vectorDatabase.forEach((item, index) => {
    const vecStr = `[${item.vec.join(', ')}...]`;
    console.log(`doc: ${item.doc}   vec: ${vecStr}\n`);
  });
  
  console.log('');
  await delay(500);



  // 5. 语义检索
  console.log('[步骤 5/7] 语义检索最相关的文档...');
  await delay(800);
  const topDocs = await retrieve(question, documents, docVectors, 3);
  
  topDocs.forEach((doc, i) => {
    console.log(`  ${i + 1}. [相似度 ${(doc.score * 100).toFixed(1)}%] ${doc.text}`);
  });
  console.log('');
  await delay(800);



  // 6. 拼接提示词
  console.log('\n[步骤 6/7] 生成提示词...');
  await delay(600);
  const prompt = generatePrompt(question, topDocs);

  console.log('─'.repeat(30),'prompt', '─'.repeat(30));
  console.log(prompt);
  console.log('─'.repeat(66));
  console.log('');
  await delay(500);



  // 7. 生成回答
  console.log('[步骤 7/7] GPT模型回答中...');
  await delay(800);
  
  // 直接返回相似度最高的那句话
  const answer = topDocs[0].text;
  const similarity = (topDocs[0].score * 100).toFixed(1);
  console.log(`\n💡 最终回答:${answer},相似度：${similarity}%`);
}

main();