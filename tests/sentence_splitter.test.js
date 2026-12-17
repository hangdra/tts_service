#!/usr/bin/env node
/* 分句纯函数测试（至少 30 条）：node tests/sentence_splitter.test.js */
'use strict';

const assert = require('assert');
const path = require('path');
const splitter = require(path.join(__dirname, '..', 'web', 'sentence-splitter.js'));
const { splitTextToSegments, splitTextToStrings } = splitter;

function texts(input, options) {
  return splitTextToStrings(input, options);
}

function seg(input, options) {
  return splitTextToSegments(input, options);
}

let total = 0;
function check(name, fn) {
  total += 1;
  try {
    fn();
  } catch (err) {
    console.error(`FAIL #${total} ${name}`);
    throw err;
  }
}

check('01 空字符串', () => assert.deepStrictEqual(texts(''), []));
check('02 纯空白', () => assert.deepStrictEqual(texts(' \n\t  '), []));
check('03 纯标点不成段', () => assert.deepStrictEqual(texts('。？！……'), []));
check('04 中文逗号不再切句', () =>
  assert.deepStrictEqual(texts('他抬头看天，风很大。'), ['他抬头看天，风很大。']));
check('05 中文句末边界', () =>
  assert.deepStrictEqual(texts('你好。世界！'), ['你好。', '世界！']));
check('06 R5 连续边界标点整体', () =>
  assert.deepStrictEqual(texts('真的吗？！不会吧……'), ['真的吗？！', '不会吧……']));
check('07 英文省略号整体', () =>
  assert.deepStrictEqual(texts('等等...然后呢？'), ['等等...', '然后呢？']));
check('08 引号外冒号与引号内标点都不切', () =>
  assert.deepStrictEqual(texts('他说：“你好，世界。”'), ['他说：“你好，世界。”']));
check('09 引号内多句仍是一段', () =>
  assert.deepStrictEqual(texts('“第一句。第二句！”'), ['“第一句。第二句！”']));
check('10 嵌套中文引号不拆', () => {
  const out = seg('“外层‘内层’文本”后面。');
  assert.strictEqual(out.length, 1);
  assert.strictEqual(out[0].text, '“外层‘内层’文本”后面。');
  assert.strictEqual(out[0].quoteDepth, 2);
});
check('11 不成对引号整段返回 unbalanced', () => {
  const out = seg('“未闭合');
  assert.strictEqual(out.length, 1);
  assert.strictEqual(out[0].text, '“未闭合');
  assert.strictEqual(out[0].unbalanced, true);
});
check('12 不成对括号整段返回 unbalanced', () => {
  const out = seg('（未闭合');
  assert.strictEqual(out.length, 1);
  assert.strictEqual(out[0].unbalanced, true);
});
check('13 交叉嵌套整段返回 unbalanced', () => {
  const out = seg('“交叉）文本”');
  assert.strictEqual(out.length, 1);
  assert.strictEqual(out[0].unbalanced, true);
});
check('14 空引号对不单独成段', () => assert.deepStrictEqual(texts('“”'), []));
check('15 空引号对不产生空段', () =>
  assert.deepStrictEqual(texts('他说“”然后走了。'), ['他说“”然后走了。']));
check('16 小数不切', () =>
  assert.deepStrictEqual(texts('版本 3.14，文件 a.py，时间 12:30。'), [
    '版本 3.14，文件 a.py，时间 12:30。',
  ]));
check('17 千分位不切', () =>
  assert.deepStrictEqual(texts('价格 1,000 元，时间 12:30:45。'), [
    '价格 1,000 元，时间 12:30:45。',
  ]));
check('18 文件名 README.md 不切', () =>
  assert.deepStrictEqual(texts('请阅读 README.md 和 a.py。'), ['请阅读 README.md 和 a.py。']));
check('19 英文缩写 Mr. 不切', () =>
  assert.deepStrictEqual(texts('Mr. Smith met Dr. Lee at 3.30.'), [
    'Mr. Smith met Dr. Lee at 3.30.',
  ]));
check('20 英文撇号不当作引号', () =>
  assert.deepStrictEqual(texts("don't stop, it's fine."), ["don't stop, it's fine."]));
check('21 英文单引号内部不切', () =>
  assert.deepStrictEqual(texts("He said, 'Don't go.'"), ["He said, 'Don't go.'"]));
check('22 英文双引号内部不切', () =>
  assert.deepStrictEqual(texts('She said "Hello, world." Then left.'), [
    'She said "Hello, world." Then left.',
  ]));
check('23 中英混排', () =>
  assert.deepStrictEqual(texts('中英 mixed 文本，ok.'), ['中英 mixed 文本，ok.']));
check('24 括号内逗号不切', () =>
  assert.deepStrictEqual(texts('他说（小声地，慢慢地），然后离开。'), [
    '他说（小声地，慢慢地），然后离开。',
  ]));
check('25 书名号内标点不切', () =>
  assert.deepStrictEqual(texts('《第一，第二》很好看。'), ['《第一，第二》很好看。']));
check('26 引号后接叙述不拆句', () =>
  assert.deepStrictEqual(texts('“走吧。”他说。'), ['“走吧。”他说。']));
check('27 引号里两句 + 叙述仍不拆', () =>
  assert.deepStrictEqual(texts('“第一句。第二句。”他说。'), ['“第一句。第二句。”他说。']));
check('28 URL / 盘符冒号保护', () =>
  assert.deepStrictEqual(texts('https://example.com/a.b 和 C:\\Users\\a.py 都正常。'), [
    'https://example.com/a.b 和 C:\\Users\\a.py 都正常。',
  ]));
check('29 日期小数点保护', () =>
  assert.deepStrictEqual(texts('2026.12.16 发布。'), ['2026.12.16 发布。']));
check('30 换行是段落边界', () =>
  assert.deepStrictEqual(texts('第一行\n第二行。'), ['第一行', '第二行。']));
check('31 引号内换行不切', () =>
  assert.deepStrictEqual(texts('“第一行\n第二行。”'), ['“第一行\n第二行。”']));
check('32 元数据字段齐全且 index 连续', () => {
  const out = seg('甲，乙。丙！');
  assert.strictEqual(out.length, 2);
  out.forEach((item, i) => {
    assert.strictEqual(item.index, i);
    assert.strictEqual(typeof item.text, 'string');
    assert.strictEqual(typeof item.softSplit, 'boolean');
    assert.strictEqual(typeof item.unbalanced, 'boolean');
    assert.strictEqual(typeof item.quoteDepth, 'number');
  });
});
check('33 长文本按自然空格软切', () => {
  const input = 'word '.repeat(60);
  const out = seg(input, { maxSegmentChars: 80 });
  assert.ok(out.length >= 2);
  assert.ok(out.every((item) => item.softSplit));
  assert.ok(out.every((item) => item.text.length <= 80));
});
check('34 长中文在“的/了/着”后软切', () => {
  const input = '这是' + '字'.repeat(100) + '的' + '字'.repeat(100);
  const out = seg(input, { maxSegmentChars: 120 });
  assert.strictEqual(out.length, 2);
  assert.ok(out[0].text.endsWith('的'));
  assert.ok(out.every((item) => item.softSplit));
});
check('35 长英文单词禁止词中硬切', () => {
  const input = 'a'.repeat(300);
  const out = seg(input, { maxSegmentChars: 100 });
  assert.strictEqual(out.length, 1);
  assert.strictEqual(out[0].text.length, 300);
  assert.strictEqual(out[0].softSplit, false);
});
check('36 长引号内容禁止切分（R1 优先）', () => {
  const input = '“' + '字'.repeat(300) + '”';
  const out = seg(input, { maxSegmentChars: 100 });
  assert.strictEqual(out.length, 1);
  assert.strictEqual(out[0].quoteDepth, 1);
});
check('37 空引号 + 空括号都不独立成段', () =>
  assert.deepStrictEqual(texts('“”（）《》'), []));
check('38 数字结尾后句点仍切句', () =>
  assert.deepStrictEqual(texts('第 1 句。第 2 句！'), ['第 1 句。', '第 2 句！']));
check('39 连续逗号句号整体', () =>
  assert.deepStrictEqual(texts('等等，。然后。'), ['等等，。', '然后。']));
check('40 嵌套英文引号配对', () => {
  const out = seg('"外层 \'内层\' 文本"后面。');
  assert.strictEqual(out.length, 1);
  assert.strictEqual(out[0].text, '"外层 \'内层\' 文本"后面。');
  assert.strictEqual(out[0].quoteDepth, 2);
  assert.strictEqual(out[0].unbalanced, false);
});

check('41 MD5 已知向量', () => {
  assert.strictEqual(
    splitter.md5Hex(''),
    'd41d8cd98f00b204e9800998ecf8427e',
  );
  assert.strictEqual(
    splitter.md5Hex('abc'),
    '900150983cd24fb0d6963f7d28e17f72',
  );
});
check('42 缓存文本规范化与 Python 一致', () => {
  assert.strictEqual(
    splitter.normalizeCacheText('  “你好”\t\n世界\u200b  '),
    '"你好" 世界',
  );
});
check('43 前端句子缓存 MD5 与 Node crypto 一致', () => {
  const crypto = require('crypto');
  const text = '  “你好”\t\n世界\u200b  ';
  const normalized = splitter.normalizeCacheText(text);
  assert.strictEqual(
    splitter.sentenceCacheMd5(text),
    crypto.createHash('md5').update(normalized, 'utf8').digest('hex'),
  );
});
check('44 英文缩写 U.S. 与时间冒号都保护', () =>
  assert.deepStrictEqual(texts('U.S. economy at 12:30.'), ['U.S. economy at 12:30.']));

console.log(`sentence-splitter tests passed: ${total} cases`);
