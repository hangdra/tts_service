#!/usr/bin/env node
/* 章节编号校验纯函数测试：node tests/chapter_utils.test.js */
'use strict';

const assert = require('assert');
const path = require('path');
const U = require(path.join(__dirname, '..', 'web', 'chapter-utils.js'));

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

check('01 阿拉伯数字', () => {
  assert.strictEqual(U.parseNumberToken('12'), 12);
  assert.strictEqual(U.parseNumberToken('001'), 1);
});
check('02 中文数字', () => {
  assert.strictEqual(U.parseNumberToken('一'), 1);
  assert.strictEqual(U.parseNumberToken('十'), 10);
  assert.strictEqual(U.parseNumberToken('十二'), 12);
  assert.strictEqual(U.parseNumberToken('二十'), 20);
  assert.strictEqual(U.parseNumberToken('一百零二'), 102);
  assert.strictEqual(U.parseNumberToken('两千零一十'), 2010);
  assert.strictEqual(U.parseNumberToken('一万二千'), 12000);
});
check('03 非法数字 token', () => {
  assert.strictEqual(U.parseNumberToken('abc'), null);
  assert.strictEqual(U.parseNumberToken(''), null);
  assert.strictEqual(U.parseNumberToken('一二x'), null);
});
check('04 从第N章/第N回提取编号', () => {
  assert.strictEqual(U.chapterNumber('第3章 开端'), 3);
  assert.strictEqual(U.chapterNumber('第十章 风起'), 10);
  assert.strictEqual(U.chapterNumber('第 12 章：归来'), 12);
  assert.strictEqual(U.chapterNumber('第二回 奇遇'), 2);
  assert.strictEqual(U.chapterNumber('第一百零二章 终局'), 102);
});
check('05 行首数字编号', () => {
  assert.strictEqual(U.chapterNumber('12. 开端'), 12);
  assert.strictEqual(U.chapterNumber('7、承接'), 7);
  assert.strictEqual(U.chapterNumber('序章'), null);
});
check('06 标题末尾括号编号', () => {
  assert.deepStrictEqual(U.parenSuffix('第一章 开端 (2)'), {base: '第一章 开端', number: 2});
  assert.deepStrictEqual(U.parenSuffix('第一章 开端（3）'), {base: '第一章 开端', number: 3});
  assert.strictEqual(U.parenSuffix('第一章 开端'), null);
});
check('07 章节编号缺漏（阿拉伯）', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第1章 开端'},
    {index: 1, title: '第2章 承接'},
    {index: 2, title: '第4章 转折'},
  ]);
  assert.strictEqual(issues.length, 1);
  assert.strictEqual(issues[0].type, 'chapter-number');
  assert.deepStrictEqual(issues[0].missing, [3]);
  assert.match(issues[0].message, /第3章/);
});
check('08 章节编号缺漏（中文）', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第一章 开端'},
    {index: 1, title: '第二章 承接'},
    {index: 2, title: '第五章 转折'},
  ]);
  assert.deepStrictEqual(issues[0].missing, [3, 4]);
});
check('09 连续编号不误报', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第1章 一'},
    {index: 1, title: '第2章 二'},
    {index: 2, title: '第3章 三'},
  ]);
  assert.deepStrictEqual(issues, []);
});
check('10 摘录从中间编号开始，不要求补 1 以前', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第10章 十'},
    {index: 1, title: '第11章 十一'},
    {index: 2, title: '第13章 十三'},
  ]);
  assert.deepStrictEqual(issues[0].missing, [12]);
});
check('11 末尾括号编号缺漏 (1)(3)', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第一章 开端(1)'},
    {index: 1, title: '第一章 开端(3)'},
  ]);
  const paren = issues.find(item => item.type === 'parenthetical');
  assert.ok(paren);
  assert.deepStrictEqual(paren.missing, [2]);
  assert.match(paren.message, /\(2\)/);
});
check('12 末尾括号编号缺漏（全角括号）', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第一卷 风起（1）'},
    {index: 1, title: '第一卷 风起（2）'},
    {index: 2, title: '第一卷 风起（4）'},
  ]);
  const paren = issues.find(item => item.type === 'parenthetical');
  assert.ok(paren);
  assert.deepStrictEqual(paren.missing, [3]);
});
check('13 不同标题的括号编号独立校验', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第一卷 风起(1)'},
    {index: 1, title: '第一卷 风起(2)'},
    {index: 2, title: '第二卷 云涌(1)'},
    {index: 3, title: '第二卷 云涌(3)'},
  ]);
  const paren = issues.filter(item => item.type === 'parenthetical');
  assert.strictEqual(paren.length, 1);
  assert.match(paren[0].message, /第二卷 云涌/);
  assert.deepStrictEqual(paren[0].missing, [2]);
});
check('14 单个括号编号不强行报缺漏', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '序章(1)'},
    {index: 1, title: '第一章 正文'},
  ]);
  assert.deepStrictEqual(issues, []);
});
check('15 同一章号下的 (1)(2) 不误报章号缺漏', () => {
  const issues = U.findChapterIssues([
    {index: 0, title: '第1章 开端(1)'},
    {index: 1, title: '第1章 开端(2)'},
    {index: 2, title: '第2章 承接'},
  ]);
  assert.deepStrictEqual(issues, []);
});
check('16 服务器端章节进度：ready 直接 100%', () => {
  assert.strictEqual(
    U.serverChapterPercent('v1', {voices: [{voice_id: 'v1', chunks_done: 1, chunks_total: 5, ready: true}]}),
    100,
  );
});
check('17 服务器端章节进度：按块数比例', () => {
  assert.strictEqual(
    U.serverChapterPercent('v1', {voices: [{voice_id: 'v1', chunks_done: 3, chunks_total: 5, ready: false}]}),
    60,
  );
});
check('18 服务器端章节进度：不同音色互不影响', () => {
  const row = {voices: [
    {voice_id: 'v_other', chunks_done: 5, chunks_total: 5, ready: true},
    {voice_id: 'v1', chunks_done: 1, chunks_total: 4, ready: false},
  ]};
  assert.strictEqual(U.serverChapterPercent('v1', row), 25);
  assert.strictEqual(U.serverChapterPercent('v_missing', row), 0);
});
check('19 服务器端章节进度：同一音色多变体取最高', () => {
  const row = {voices: [
    {voice_id: 'v1', chunks_done: 1, chunks_total: 4},
    {voice_id: 'v1', chunks_done: 4, chunks_total: 4},
  ]};
  assert.strictEqual(U.serverChapterPercent('v1', row), 100);
});
check('20 服务器端章节进度：无数据 / 无音频', () => {
  assert.strictEqual(U.serverChapterPercent('v1', {}), 0);
  assert.strictEqual(U.serverChapterPercent('', {voices: [{voice_id: 'v1', ready: true}]}), 0);
});
check('21 服务器端章节进度：只统计当前语速的 variant', () => {
  const row = {voices: [
    {voice_id: 'v1', variant_id: 'v1-s0090', chunks_done: 4, chunks_total: 4, ready: true},
    {voice_id: 'v1', variant_id: 'v1-s0100', chunks_done: 1, chunks_total: 4, ready: false},
  ]};
  assert.strictEqual(U.serverChapterPercent('v1', row, 'v1-s0100'), 25);
});
check('22 每千字耗时换算', () => {
  assert.strictEqual(U.perThousandSeconds(100, 1000), 100);
  assert.strictEqual(U.perThousandSeconds(50, 500), 100);
  assert.strictEqual(U.perThousandSeconds(0, 1000), 0);
});
check('23 每千字耗时非法输入', () => {
  assert.strictEqual(U.perThousandSeconds(10, 0), null);
  assert.strictEqual(U.perThousandSeconds(-1, 100), null);
  assert.strictEqual(U.perThousandSeconds('x', 100), null);
});
check('24 本地章节进度：按服务端总块数计算', () => {
  const row = {
    sentences: 30,
    voices: [{voice_id: 'v1', chunks_done: 3, chunks_total: 3, ready: true}],
    local: [{voice_id: 'v1', chunks: 2}],
  };
  assert.strictEqual(U.localChapterPercent('v1', row, 10), 66.7);
});
check('25 本地章节进度：无本地数据为 0', () => {
  const row = {
    sentences: 30,
    voices: [{voice_id: 'v1', chunks_done: 3, chunks_total: 3}],
    local: [],
  };
  assert.strictEqual(U.localChapterPercent('v1', row, 10), 0);
});
check('26 本地章节进度：无服务端总块数时按每块句数推算', () => {
  const row = {
    sentences: 25,
    voices: [],
    local: [{voice_id: 'v1', chunks: 2}],
  };
  assert.strictEqual(U.localChapterPercent('v1', row, 10), 66.7);
});
check('27 本地章节进度：只统计当前音色', () => {
  const row = {
    sentences: 20,
    voices: [{voice_id: 'v1', chunks_total: 2}, {voice_id: 'v2', chunks_total: 2}],
    local: [{voice_id: 'v2', chunks: 2}],
  };
  assert.strictEqual(U.localChapterPercent('v1', row, 10), 0);
  assert.strictEqual(U.localChapterPercent('v2', row, 10), 100);
});
check('28 本地章节进度：已有本地块但无任何期望值，按已完成处理', () => {
  assert.strictEqual(
    U.localChapterPercent('v1', {local: [{voice_id: 'v1', chunks: 3}]}, 10),
    100,
  );
});

console.log(`chapter-utils tests passed: ${total} cases`);
